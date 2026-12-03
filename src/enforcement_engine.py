"""
Automated Traffic Law Enforcement & E-Challan Engine.
Implements violation rules under Bangladesh Road Transport Act 2018 (সড়ক পরিবহন আইন ২০১৮),
generates official digital E-Challans, Bengali SMS notifications, and Police/RAB Hotlist Dispatches.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from src.brta_database import BRTADatabase, VehicleRecord
ENFORCE_OUT = ROOT / "outputs" / "enforcement"


@dataclass
class EChallan:
    challan_id: str
    timestamp: str
    location: str
    camera_id: str
    plate_bn: str
    plate_en: str
    vehicle_type: str
    owner_name: str
    owner_phone: str
    violation_title_bn: str
    violation_title_en: str
    legal_section: str
    fine_amount_bdt: int
    sms_text_bn: str
    evidence_image_path: str


@dataclass
class PoliceHotlistAlert:
    alert_id: str
    timestamp: str
    priority: str
    crime_type: str
    case_no: str
    hotlist_reason: str
    location: str
    camera_id: str
    plate_bn: str
    plate_en: str
    vehicle_type: str
    owner_name: str
    direction_of_travel: str
    assigned_patrol_units: list[str]
    evidence_image_path: str


class EnforcementEngine:
    """Evaluates detections, matches BRTA records, and issues E-Challans or Police Alerts."""

    # Violation codes according to Bangladesh Road Transport Act 2018
    FINE_SCHEDULE = {
        "RED_LIGHT": {
            "title_bn": "ট্রাফিক সিগন্যাল অমান্য (লাল বাতি অতিক্রম)",
            "title_en": "Traffic Light Violation (Red Light Jumping)",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ৮৭ ও ৮৯ ধারা",
            "fine_bdt": 5000,
        },
        "WRONG_WAY": {
            "title_bn": "উল্টো পথে গাড়ি চালানো (বিপজ্জনক ড্রাইভ)",
            "title_en": "Wrong-Way Driving (Dangerous Driving)",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ৮৯ ও ৯২(১) ধারা",
            "fine_bdt": 3000,
        },
        "BUS_LANE": {
            "title_bn": "বাস লেন / সংরক্ষিত লেনে অবৈধ প্রবেশ",
            "title_en": "Bus Priority Lane Unauthorized Intrusion",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ৮৭ ও ৯০ ধারা",
            "fine_bdt": 2500,
        },
        "EXPIRED_FITNESS": {
            "title_bn": "মেয়াদোত্তীর্ণ বা অবৈধ ফিটনেস সনদ",
            "title_en": "Operating with Expired Fitness Certificate",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ২৫ ও ৭৫ ধারা",
            "fine_bdt": 10000,
        },
        "EXPIRED_TAX": {
            "title_bn": "মেয়াদোত্তীর্ণ ট্যাক্স টোকেন (বকেয়া কর)",
            "title_en": "Expired Tax Token (Unpaid Road Tax)",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ২৬ ও ৭৬ ধারা",
            "fine_bdt": 5000,
        },
        "ROUTE_VIOLATION": {
            "title_bn": "অনুমোদিত রুট পারমিট লঙ্ঘন (অবৈধ রুট)",
            "title_en": "Route Permit Violation (Unauthorized Route)",
            "section": "সড়ক পরিবহন আইন ২০১৮ এর ২৮ ও ৭৭ ধারা",
            "fine_bdt": 10000,
        },
    }

    def __init__(self, db: Optional[BRTADatabase] = None) -> None:
        self.db = db or BRTADatabase()
        self.evidence_dir = ENFORCE_OUT / "evidence"
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self._challan_counter = 1001
        self._alert_counter = 501

    def process_incident(
        self,
        image_path: Path,
        plate_box: list[int],
        detected_plate_text: str,
        location: str = "Farmgate Intersection, Dhaka",
        camera_id: str = "DMP-CAM-08",
        simulated_traffic_event: Optional[str] = None,
        direction: str = "Inbound towards Shahbagh",
    ) -> tuple[list[EChallan], Optional[PoliceHotlistAlert]]:
        """
        Processes a vehicle detection:
        1. Checks physical violations (Red light, Wrong way, Bus lane).
        2. Cross-checks BRTA database (Fitness, Tax token, Route permit).
        3. Cross-checks Police/RAB Hotlist (Stolen/Wanted).
        4. Generates E-Challans and Police Dispatches.
        """
        vehicle = self.db.lookup_vehicle(detected_plate_text)
        if not vehicle:
            # Fallback mock vehicle if plate couldn't be matched
            vehicle = VehicleRecord(
                plate_bn=detected_plate_text or "ঢাকা মেট্রো-গ ১১-০০০০",
                plate_en="DHAKA METRO-GA 11-0000",
                vehicle_type="Private Car",
                owner_name="Unknown Owner (Unregistered)",
                owner_phone="+8801700000000",
                engine_number="UNKNOWN",
                chassis_number="UNKNOWN",
                fitness_expiry="2024-01-01",
                tax_token_expiry="2024-01-01",
                route_permit="All Bangladesh",
            )

        issued_challans: list[EChallan] = []
        hotlist_alert: Optional[PoliceHotlistAlert] = None
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. Check Police / RAB Hotlist (Stolen / Wanted)
        hotlist_info = self.db.check_hotlist(vehicle)
        if hotlist_info["is_hotlist_hit"]:
            alert_id = f"RAB-ALERT-{datetime.now().year}-{self._alert_counter}"
            self._alert_counter += 1

            evidence_img = self._create_evidence_image(
                image_path=image_path,
                plate_box=plate_box,
                title=f"CRITICAL POLICE ALERT: {hotlist_info['reason']}",
                subtitle=f"Vehicle: {vehicle.plate_bn} | Case: {vehicle.police_case_no}",
                is_police_alert=True,
            )

            patrol_units = [
                "RAB-10 Headquarters Patrol",
                f"{location.split(',')[0]} Thana Mobile Patrol Unit",
                "DMP Traffic Highway Intercept Team",
            ]

            hotlist_alert = PoliceHotlistAlert(
                alert_id=alert_id,
                timestamp=now_str,
                priority="CRITICAL - EMERGENCY INTERCEPT",
                crime_type="STOLEN VEHICLE" if vehicle.is_stolen else "WANTED IN CRIMINAL CASE",
                case_no=vehicle.police_case_no,
                hotlist_reason=vehicle.hotlist_reason,
                location=location,
                camera_id=camera_id,
                plate_bn=vehicle.plate_bn,
                plate_en=vehicle.plate_en,
                vehicle_type=vehicle.vehicle_type,
                owner_name=vehicle.owner_name,
                direction_of_travel=direction,
                assigned_patrol_units=patrol_units,
                evidence_image_path=str(evidence_img),
            )

        # 2. Check Traffic Event Violations (Red light, Wrong way, Bus lane)
        if simulated_traffic_event in self.FINE_SCHEDULE:
            challan = self._create_challan_record(
                event_code=simulated_traffic_event,
                vehicle=vehicle,
                location=location,
                camera_id=camera_id,
                image_path=image_path,
                plate_box=plate_box,
                now_str=now_str,
            )
            issued_challans.append(challan)

        # 3. Check BRTA Document Expiry (Fitness & Tax Token)
        doc_status = self.db.check_document_validity(vehicle)
        if not doc_status["fitness_valid"]:
            challan = self._create_challan_record(
                event_code="EXPIRED_FITNESS",
                vehicle=vehicle,
                location=location,
                camera_id=camera_id,
                image_path=image_path,
                plate_box=plate_box,
                now_str=now_str,
                custom_note=f"(Expired: {vehicle.fitness_expiry})",
            )
            issued_challans.append(challan)

        if not doc_status["tax_valid"]:
            challan = self._create_challan_record(
                event_code="EXPIRED_TAX",
                vehicle=vehicle,
                location=location,
                camera_id=camera_id,
                image_path=image_path,
                plate_box=plate_box,
                now_str=now_str,
                custom_note=f"(Expired: {vehicle.tax_token_expiry})",
            )
            issued_challans.append(challan)

        # 4. Check Route Permit Violation
        route_status = self.db.check_route_permit(vehicle, location)
        if route_status["route_violation"]:
            challan = self._create_challan_record(
                event_code="ROUTE_VIOLATION",
                vehicle=vehicle,
                location=location,
                camera_id=camera_id,
                image_path=image_path,
                plate_box=plate_box,
                now_str=now_str,
                custom_note=f"({route_status['reason']})",
            )
            issued_challans.append(challan)

        return issued_challans, hotlist_alert

    def _create_challan_record(
        self,
        event_code: str,
        vehicle: VehicleRecord,
        location: str,
        camera_id: str,
        image_path: Path,
        plate_box: list[int],
        now_str: str,
        custom_note: str = "",
    ) -> EChallan:
        info = self.FINE_SCHEDULE[event_code]
        challan_id = f"DMP-ECH-{datetime.now().year}-{self._challan_counter}"
        self._challan_counter += 1

        title_bn = f"{info['title_bn']} {custom_note}".strip()
        title_en = f"{info['title_en']} {custom_note}".strip()

        evidence_path = self._create_evidence_image(
            image_path=image_path,
            plate_box=plate_box,
            title=f"E-CHALLAN: {info['title_en']}",
            subtitle=f"{vehicle.plate_en} | Fine: BDT {info['fine_bdt']:,} | {info['section']}",
            is_police_alert=False,
        )

        sms_body = (
            f"ডিএমপি ট্রাফিক ই-চালান বিজ্ঞপ্তি:\n"
            f"গাড়ি: {vehicle.plate_bn}\n"
            f"অপরাধ: {info['title_bn']}\n"
            f"আইন: {info['section']}\n"
            f"জরিমানা: {info['fine_bdt']:,} টাকা\n"
            f"স্থান: {location} ({camera_id})\n"
            f"চালান নং: {challan_id}\n"
            f"৭ দিনের মধ্যে bKash/Nagad বা নিকটস্থ ট্রাফিক অফিসে পরিশোধ করুন। - বাংলাদেশ পুলিশ / ডিএমপি"
        )

        return EChallan(
            challan_id=challan_id,
            timestamp=now_str,
            location=location,
            camera_id=camera_id,
            plate_bn=vehicle.plate_bn,
            plate_en=vehicle.plate_en,
            vehicle_type=vehicle.vehicle_type,
            owner_name=vehicle.owner_name,
            owner_phone=vehicle.owner_phone,
            violation_title_bn=title_bn,
            violation_title_en=title_en,
            legal_section=info["section"],
            fine_amount_bdt=info["fine_bdt"],
            sms_text_bn=sms_body,
            evidence_image_path=str(evidence_path),
        )

    def _create_evidence_image(
        self,
        image_path: Path,
        plate_box: list[int],
        title: str,
        subtitle: str,
        is_police_alert: bool = False,
    ) -> Path:
        """Annotates vehicle snapshot with clear visual violation and plate highlights."""
        img = cv2.imread(str(image_path))
        if img is None:
            # Create a blank fallback canvas if file reading fails
            img = np.zeros((480, 640, 3), dtype=np.uint8)

        h, w = img.shape[:2]

        # 1. Draw plate bounding box
        x1, y1, x2, y2 = plate_box
        box_color = (0, 0, 255) if is_police_alert else (0, 165, 255) # Red for Alert, Orange for Challan
        cv2.rectangle(img, (x1, y1), (x2, y2), box_color, 3)

        # 2. Draw Top Information Banner
        banner_h = 75
        overlay = img.copy()
        banner_bg = (20, 20, 180) if is_police_alert else (30, 30, 30) # Dark Red vs Dark Charcoal
        cv2.rectangle(overlay, (0, 0), (w, banner_h), banner_bg, -1)
        cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

        # Text on banner
        cv2.putText(
            img,
            title,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            subtitle,
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # 3. Plate Crop Thumbnail Inset in Corner
        if y2 > y1 and x2 > x1:
            crop = img[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)].copy()
            if crop.size > 0:
                thumb_w = min(180, w // 3)
                thumb_h = int(crop.shape[0] * (thumb_w / max(1, crop.shape[1])))
                crop_resized = cv2.resize(crop, (thumb_w, thumb_h))

                # Draw inset border at bottom right
                pos_y = h - thumb_h - 15
                pos_x = w - thumb_w - 15
                cv2.rectangle(
                    img,
                    (pos_x - 3, pos_y - 25),
                    (pos_x + thumb_w + 3, pos_y + thumb_h + 3),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    img,
                    "PLATE EVIDENCE",
                    (pos_x, pos_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                )
                img[pos_y : pos_y + thumb_h, pos_x : pos_x + thumb_w] = crop_resized

        out_fname = f"evidence_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        out_path = self.evidence_dir / out_fname
        cv2.imwrite(str(out_path), img)
        return out_path
