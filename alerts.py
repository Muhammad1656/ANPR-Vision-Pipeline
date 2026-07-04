"""
alerts.py
----------
Feature 4 -- Email & SMS Alert System

Kab use karo:
  - Koi stolen/wanted vehicle detect ho
  - Blocklist mein plate match ho
  - High-speed violation ho
  - Traffic jam alert bhejni ho

How it works:
  1. `blocked_plates.csv` mein plates add karo
  2. Pipeline jab koi plate detect kare, yeh file check hoti hai
  3. Match hone par Email + SMS automatically jata hai

Requirements:
  - Gmail account (email alerts ke liye)
  - Gmail App Password (normal password kaam nahi karta)
  - Optional: Twilio account (SMS ke liye)

Gmail App Password kaise banaye:
  1. Google Account → Security → 2-Step Verification ON karo
  2. Security → App Passwords → "Mail" + "Windows Computer"
  3. 16-digit password copy karo
  4. .env file mein paste karo (neeche dekho)
"""

import csv
import logging
import os
import smtplib
from dataclasses import dataclass, field
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import List, Optional

import numpy as np

logger = logging.getLogger("anpr.alerts")


# ---------------------------------------------------------------------------
# Configuration -- in values ko .env ya environment variables se load karo
# Direct code mein mat likho (security risk!)
# ---------------------------------------------------------------------------
@dataclass
class AlertConfig:
    # --- Email (Gmail) ---
    sender_email: str = os.environ.get("ALERT_EMAIL", "your_gmail@gmail.com")
    sender_app_password: str = os.environ.get("ALERT_PASSWORD", "xxxx xxxx xxxx xxxx")
    recipient_emails: List[str] = field(default_factory=lambda: [
        os.environ.get("ALERT_RECIPIENT", "admin@example.com")
    ])

    # --- SMS via Twilio (optional) ---
    twilio_account_sid: str = os.environ.get("TWILIO_SID", "")
    twilio_auth_token: str = os.environ.get("TWILIO_TOKEN", "")
    twilio_from_number: str = os.environ.get("TWILIO_FROM", "")
    alert_phone_number: str = os.environ.get("ALERT_PHONE", "+923001234567")

    # --- Blocklist ---
    blocked_plates_csv: str = "blocked_plates.csv"

    # --- Cooldown: same plate ke liye kitni baar alert bhejo ---
    alert_cooldown_minutes: int = 30


class AlertSystem:
    """
    Blocklisted vehicle detect hone par Email + SMS bhejta hai.

    Usage (pipeline.py mein):
        from alerts import AlertSystem, AlertConfig

        alert_cfg = AlertConfig()
        alert_system = AlertSystem(alert_cfg)

        # jab bhi plate detect ho:
        alert_system.check_and_alert(
            plate_number="ABC1234",
            vehicle_type="Car",
            ocr_confidence=0.91,
            plate_crop=cropped_image   # numpy array (optional)
        )
    """

    def __init__(self, config: AlertConfig):
        self.config = config
        self.blocked_plates = self._load_blocked_plates()
        self._already_alerted = {}   # {plate: last_alert_time}
        logger.info(
            "AlertSystem ready. %d plates in blocklist. Email → %s",
            len(self.blocked_plates), config.recipient_emails
        )

    # ------------------------------------------------------------------
    # Blocklist management
    # ------------------------------------------------------------------
    def _load_blocked_plates(self) -> dict:
        """
        blocked_plates.csv format:
        PlateNumber,Reason,AddedDate
        ABC1234,Stolen vehicle,2026-01-01
        XYZ999,Expired registration,2026-02-15
        """
        plates = {}
        if not os.path.isfile(self.config.blocked_plates_csv):
            self._create_sample_blocklist()
        try:
            with open(self.config.blocked_plates_csv, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    plates[row["PlateNumber"].strip().upper()] = row.get("Reason", "Unknown")
        except Exception as exc:
            logger.warning("Could not load blocklist: %s", exc)
        return plates

    def _create_sample_blocklist(self):
        """Sample blocklist banata hai agar file nahi hai"""
        with open(self.config.blocked_plates_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["PlateNumber", "Reason", "AddedDate"])
            writer.writerow(["ABC1234", "Stolen vehicle", "2026-01-01"])
            writer.writerow(["XYZ999", "Expired registration", "2026-02-15"])
        logger.info("Sample blocked_plates.csv created. Edit this file with real plates.")

    def add_to_blocklist(self, plate_number: str, reason: str = "Manually added"):
        """Runtime mein blocklist mein plate add karo"""
        plate_number = plate_number.upper().strip()
        self.blocked_plates[plate_number] = reason
        with open(self.config.blocked_plates_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([plate_number, reason, datetime.now().strftime("%Y-%m-%d")])
        logger.info("Added '%s' to blocklist (%s)", plate_number, reason)

    def reload_blocklist(self):
        """Blocklist ko disk se dobara load karo (hotreload)"""
        self.blocked_plates = self._load_blocked_plates()
        logger.info("Blocklist reloaded: %d plates", len(self.blocked_plates))

    # ------------------------------------------------------------------
    # Main check
    # ------------------------------------------------------------------
    def check_and_alert(self, plate_number: str, vehicle_type: str,
                         ocr_confidence: float, plate_crop: Optional[np.ndarray] = None) -> bool:
        """
        Plate number blocklist se match karo.
        Match hone par email (+ SMS agar configured) bhejo.
        Returns True agar alert bheja gaya.
        """
        if not plate_number:
            return False

        plate_upper = plate_number.upper()
        if plate_upper not in self.blocked_plates:
            return False

        # Cooldown check -- same plate ko baar baar alert mat bhejo
        now = datetime.now()
        last_alert = self._already_alerted.get(plate_upper)
        if last_alert:
            minutes_since = (now - last_alert).total_seconds() / 60
            if minutes_since < self.config.alert_cooldown_minutes:
                logger.debug(
                    "Cooldown active for '%s' (%.1f min since last alert)",
                    plate_upper, minutes_since
                )
                return False

        reason = self.blocked_plates[plate_upper]
        self._already_alerted[plate_upper] = now

        logger.warning(
            "BLOCKLISTED VEHICLE DETECTED: %s (%s) - Reason: %s",
            plate_upper, vehicle_type, reason
        )

        # Email bhejo
        email_sent = self._send_email_alert(
            plate_number=plate_upper,
            vehicle_type=vehicle_type,
            reason=reason,
            ocr_confidence=ocr_confidence,
            plate_crop=plate_crop,
            timestamp=now,
        )

        # SMS bhejo (sirf agar Twilio configured hai)
        sms_sent = False
        if self.config.twilio_account_sid and self.config.twilio_auth_token:
            sms_sent = self._send_sms_alert(plate_upper, vehicle_type, reason)

        logger.info(
            "Alerts fired for '%s' → email=%s sms=%s",
            plate_upper, email_sent, sms_sent
        )
        return email_sent or sms_sent

    # ------------------------------------------------------------------
    # Email
    # ------------------------------------------------------------------
    def _send_email_alert(self, plate_number: str, vehicle_type: str, reason: str,
                           ocr_confidence: float, plate_crop: Optional[np.ndarray],
                           timestamp: datetime) -> bool:
        """
        Gmail SMTP SSL se HTML email bhejo.
        Plate crop image bhi attach hoti hai agar available ho.
        """
        try:
            msg = MIMEMultipart("related")
            msg["Subject"] = f"🚨 ANPR ALERT — Blocklisted Plate Detected: {plate_number}"
            msg["From"] = self.config.sender_email
            msg["To"] = ", ".join(self.config.recipient_emails)

            html_body = f"""
            <html><body style="font-family:Arial,sans-serif;max-width:600px;margin:auto;">
              <div style="background:#d32f2f;color:white;padding:20px;border-radius:8px 8px 0 0;">
                <h2 style="margin:0;">🚨 Blocklisted Vehicle Detected</h2>
              </div>
              <div style="border:1px solid #ccc;padding:20px;border-radius:0 0 8px 8px;">
                <table style="width:100%;border-collapse:collapse;">
                  <tr style="background:#f5f5f5;">
                    <td style="padding:10px;font-weight:bold;">Plate Number</td>
                    <td style="padding:10px;color:#d32f2f;font-size:1.3em;font-weight:bold;">{plate_number}</td>
                  </tr>
                  <tr>
                    <td style="padding:10px;font-weight:bold;">Vehicle Type</td>
                    <td style="padding:10px;">{vehicle_type}</td>
                  </tr>
                  <tr style="background:#f5f5f5;">
                    <td style="padding:10px;font-weight:bold;">Reason</td>
                    <td style="padding:10px;">{reason}</td>
                  </tr>
                  <tr>
                    <td style="padding:10px;font-weight:bold;">OCR Confidence</td>
                    <td style="padding:10px;">{ocr_confidence:.1%}</td>
                  </tr>
                  <tr style="background:#f5f5f5;">
                    <td style="padding:10px;font-weight:bold;">Date & Time</td>
                    <td style="padding:10px;">{timestamp.strftime('%Y-%m-%d %H:%M:%S')}</td>
                  </tr>
                </table>
                {'<br><img src="cid:plate_crop" style="max-width:100%;border:2px solid #d32f2f;">' if plate_crop is not None else '<p><i>No plate crop available.</i></p>'}
                <hr>
                <p style="color:#888;font-size:0.8em;">This alert was generated automatically by the ANPR Pipeline.</p>
              </div>
            </body></html>
            """

            msg_alt = MIMEMultipart("alternative")
            msg.attach(msg_alt)
            msg_alt.attach(MIMEText(html_body, "html"))

            # Plate crop image attach karo
            if plate_crop is not None:
                try:
                    import cv2
                    _, buf = cv2.imencode(".jpg", plate_crop)
                    img_attachment = MIMEImage(buf.tobytes(), name="plate_crop.jpg")
                    img_attachment.add_header("Content-ID", "<plate_crop>")
                    msg.attach(img_attachment)
                except Exception:
                    pass

            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as server:
                server.login(self.config.sender_email, self.config.sender_app_password)
                server.sendmail(
                    self.config.sender_email,
                    self.config.recipient_emails,
                    msg.as_string(),
                )
            logger.info("Email alert sent to %s", self.config.recipient_emails)
            return True

        except smtplib.SMTPAuthenticationError:
            logger.error(
                "Gmail auth failed. Make sure you are using an App Password, not your normal Gmail password. "
                "Google Account → Security → 2-Step Verification → App Passwords."
            )
            return False
        except Exception as exc:
            logger.error("Email alert failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    # SMS (Twilio)
    # ------------------------------------------------------------------
    def _send_sms_alert(self, plate_number: str, vehicle_type: str, reason: str) -> bool:
        """
        Twilio se SMS bhejo.
        Pehle `pip install twilio` run karo.
        https://console.twilio.com par free trial account banao.
        """
        try:
            from twilio.rest import Client   # type: ignore
        except ImportError:
            logger.warning(
                "Twilio not installed. Run: pip install twilio\n"
                "Then add TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM to your environment."
            )
            return False

        try:
            client = Client(self.config.twilio_account_sid, self.config.twilio_auth_token)
            message = client.messages.create(
                body=(
                    f"ANPR ALERT\n"
                    f"Plate: {plate_number}\n"
                    f"Type: {vehicle_type}\n"
                    f"Reason: {reason}\n"
                    f"Time: {datetime.now().strftime('%H:%M:%S')}"
                ),
                from_=self.config.twilio_from_number,
                to=self.config.alert_phone_number,
            )
            logger.info("SMS sent: SID=%s", message.sid)
            return True
        except Exception as exc:
            logger.error("SMS alert failed: %s", exc)
            return False


# ---------------------------------------------------------------------------
# Quick standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")

    cfg = AlertConfig()
    system = AlertSystem(cfg)

    print("\n--- Blocklist ---")
    for plate, reason in system.blocked_plates.items():
        print(f"  {plate}: {reason}")

    print("\n--- Simulating detection of a blocklisted plate ---")
    import numpy as np
    dummy_crop = np.full((30, 120, 3), 200, dtype=np.uint8)

    fired = system.check_and_alert(
        plate_number="ABC1234",
        vehicle_type="Car",
        ocr_confidence=0.91,
        plate_crop=dummy_crop,
    )
    print(f"Alert fired: {fired}")
    if not fired:
        print("(No alert fired - likely email credentials not set yet. See README.)")
