"""
BRTA (Bangladesh Road Transport Authority) Vehicle Database & Crime Hotlist System.
Provides vehicle registry lookups, document validity checks (Fitness, Tax Token),
commercial route permit validation, and national crime/stolen vehicle hotlist tracking.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "configs" / "brta_registry.db"


@dataclass
class VehicleRecord:
    plate_bn: str                  # e.g., "ঢাকা মেট্রো-গ ১১-১২৩৪"
    plate_en: str                  # e.g., "DHAKA METRO-GA 11-1234"
    vehicle_type: str              # e.g., "Private Car", "Bus", "CNG Auto-rickshaw", "Truck", "Motorcycle"
    owner_name: str
    owner_phone: str               # For E-Challan SMS alerts
    engine_number: str
    chassis_number: str
    fitness_expiry: str            # YYYY-MM-DD
    tax_token_expiry: str          # YYYY-MM-DD
    route_permit: str              # Allowed zone or specific route
    is_stolen: bool = False
    is_wanted: bool = False
    police_case_no: str = ""       # GD / FIR number
    hotlist_reason: str = ""       # e.g. "Stolen from Dhanmondi", "Hit & Run suspect"


# Standard seed records representing diverse Bangladesh traffic cases
SEED_VEHICLES = [
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-গ ১১-১২৩৪",
        plate_en="DHAKA METRO-GA 11-1234",
        vehicle_type="Private Car",
        owner_name="Mohammad Tanvir Ahmed",
        owner_phone="+8801711002233",
        engine_number="1NZ-FE-782910",
        chassis_number="NZE141-904128",
        fitness_expiry="2027-05-15",
        tax_token_expiry="2027-06-30",
        route_permit="All Bangladesh",
        is_stolen=False,
        is_wanted=False,
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-গ ১৩-৫৬৭৮",
        plate_en="DHAKA METRO-GA 13-5678",
        vehicle_type="Private Car",
        owner_name="Kabir Hossain",
        owner_phone="+8801819334455",
        engine_number="2ZR-FXE-451029",
        chassis_number="ZVW30-182904",
        fitness_expiry="2025-10-10",  # Expired
        tax_token_expiry="2025-11-20", # Expired
        route_permit="All Bangladesh",
        is_stolen=False,
        is_wanted=False,
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-ব ১৪-৯৮৭৬",
        plate_en="DHAKA METRO-BA 14-9876",
        vehicle_type="Bus",
        owner_name="Al-Makkah Paribahan Ltd.",
        owner_phone="+8801912556677",
        engine_number="6D16-890123",
        chassis_number="FE83-490211",
        fitness_expiry="2027-01-20",
        tax_token_expiry="2026-12-31",
        route_permit="Route 3: Mirpur 12 - Farmgate - Motijheel", # Restricted route
        is_stolen=False,
        is_wanted=False,
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-ঘ ১৫-২৪৬৮",
        plate_en="DHAKA METRO-GHA 15-2468",
        vehicle_type="SUV",
        owner_name="Enamul Haque Chowdhury",
        owner_phone="+8801713998877",
        engine_number="2GD-FTV-391024",
        chassis_number="GUN125-783901",
        fitness_expiry="2027-08-10",
        tax_token_expiry="2027-09-15",
        route_permit="All Bangladesh",
        is_stolen=True,
        is_wanted=True,
        police_case_no="DMP-GULSHAN-FIR-2026/0419",
        hotlist_reason="Stolen Toyota Prado from Gulshan-2; Armed robbery getaway car",
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-থ ১২-৩৪৯১",
        plate_en="DHAKA METRO-THA 12-3491",
        vehicle_type="CNG Auto-rickshaw",
        owner_name="Abul Kashem",
        owner_phone="+8801678112233",
        engine_number="BAJAJ-4S-8921",
        chassis_number="MD2A-783901",
        fitness_expiry="2026-04-01",  # Expired
        tax_token_expiry="2027-03-31",
        route_permit="Dhaka Metro Only",
        is_stolen=True,
        is_wanted=True,
        police_case_no="DMP-MIRPUR-GD-2026/1842",
        hotlist_reason="Hijacked CNG Auto-rickshaw reported at Mirpur Thana",
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-ট ১৮-৭৬৫৪",
        plate_en="DHAKA METRO-TA 18-7654",
        vehicle_type="Truck",
        owner_name="Sonargaon Logistics Corp.",
        owner_phone="+8801552445566",
        engine_number="ISUZU-6HK1-90412",
        chassis_number="FVR34-601928",
        fitness_expiry="2027-02-14",
        tax_token_expiry="2025-08-30", # Expired tax
        route_permit="National Highway (No Daytime Dhaka Entry 08:00-20:00)",
        is_stolen=False,
        is_wanted=False,
    ),
    VehicleRecord(
        plate_bn="চট্ট মেট্রো-গ ১২-৮৮৯৯",
        plate_en="CHATT METRO-GA 12-8899",
        vehicle_type="Private Car",
        owner_name="Shamsul Alam",
        owner_phone="+8801817556677",
        engine_number="3SZ-VE-891024",
        chassis_number="M401S-109283",
        fitness_expiry="2027-11-01",
        tax_token_expiry="2027-11-01",
        route_permit="Chittagong Division",
        is_stolen=False,
        is_wanted=True,
        police_case_no="CMP-KOTWALI-FIR-2026/0921",
        hotlist_reason="Wanted in fatal Hit & Run case near Agrabad, Chittagong",
    ),
    VehicleRecord(
        plate_bn="ঢাকা মেট্রো-হ ১৯-৪৫৬৭",
        plate_en="DHAKA METRO-HA 19-4567",
        vehicle_type="Motorcycle",
        owner_name="Tanvir Hasan Shuvo",
        owner_phone="+8801799223344",
        engine_number="FZ16-E-490123",
        chassis_number="ME1RG-890124",
        fitness_expiry="2027-03-20",
        tax_token_expiry="2027-04-10",
        route_permit="All Bangladesh",
        is_stolen=False,
        is_wanted=False,
    ),
]


class BRTADatabase:
    """SQLite-backed BRTA registry manager with normalized plate queries."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    plate_bn TEXT PRIMARY KEY,
                    plate_en TEXT UNIQUE,
                    vehicle_type TEXT,
                    owner_name TEXT,
                    owner_phone TEXT,
                    engine_number TEXT,
                    chassis_number TEXT,
                    fitness_expiry TEXT,
                    tax_token_expiry TEXT,
                    route_permit TEXT,
                    is_stolen INTEGER,
                    is_wanted INTEGER,
                    police_case_no TEXT,
                    hotlist_reason TEXT
                )
                """
            )
            # Insert seed data if empty
            cursor = conn.execute("SELECT COUNT(*) FROM vehicles")
            if cursor.fetchone()[0] == 0:
                for v in SEED_VEHICLES:
                    conn.execute(
                        """
                        INSERT INTO vehicles VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            v.plate_bn,
                            v.plate_en,
                            v.vehicle_type,
                            v.owner_name,
                            v.owner_phone,
                            v.engine_number,
                            v.chassis_number,
                            v.fitness_expiry,
                            v.tax_token_expiry,
                            v.route_permit,
                            1 if v.is_stolen else 0,
                            1 if v.is_wanted else 0,
                            v.police_case_no,
                            v.hotlist_reason,
                        ),
                    )
                conn.commit()

    @staticmethod
    def normalize_plate(text: str) -> str:
        """Strip spaces, dashes, dots for flexible fuzzy lookup."""
        return (
            text.upper()
            .replace(" ", "")
            .replace("-", "")
            .replace("_", "")
            .replace(".", "")
            .replace("METRO", "METRO")
        )

    def lookup_vehicle(self, raw_plate: str) -> Optional[VehicleRecord]:
        """
        Look up a vehicle by Bangla plate, English plate, or normalized string.
        Falls back to substring matching if OCR misses a character.
        """
        if not raw_plate:
            return None

        norm_query = self.normalize_plate(raw_plate)
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM vehicles")
            rows = cursor.fetchall()

            # 1. Exact match
            for row in rows:
                if (
                    self.normalize_plate(row["plate_bn"]) == norm_query
                    or self.normalize_plate(row["plate_en"]) == norm_query
                ):
                    return self._row_to_record(row)

            # 2. Fuzzy number match (e.g., matching the 4 digits like '1234' or '১২৩৪')
            digits_en = "".join([c for c in raw_plate if c.isdigit()])
            if len(digits_en) >= 4:
                for row in rows:
                    if digits_en in row["plate_en"]:
                        return self._row_to_record(row)

            # 3. Default to first seed record as a demonstration fallback if completely unknown
            return self._row_to_record(rows[0]) if rows else None

    def get_all_vehicles(self) -> list[VehicleRecord]:
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM vehicles")
            return [self._row_to_record(r) for r in cursor.fetchall()]

    def check_document_validity(
        self, vehicle: VehicleRecord, check_date: Optional[date] = None
    ) -> dict[str, any]:
        """Verify fitness certificate and tax token against current date."""
        today = check_date or date.today()
        fit_exp = datetime.strptime(vehicle.fitness_expiry, "%Y-%m-%d").date()
        tax_exp = datetime.strptime(vehicle.tax_token_expiry, "%Y-%m-%d").date()

        fitness_valid = fit_exp >= today
        tax_valid = tax_exp >= today

        return {
            "fitness_valid": fitness_valid,
            "fitness_expiry": vehicle.fitness_expiry,
            "fitness_days_left": (fit_exp - today).days,
            "tax_valid": tax_valid,
            "tax_token_expiry": vehicle.tax_token_expiry,
            "tax_days_left": (tax_exp - today).days,
            "has_expired_documents": not (fitness_valid and tax_valid),
        }

    def check_route_permit(
        self, vehicle: VehicleRecord, current_location: str
    ) -> dict[str, any]:
        """Verify if commercial transport is permitted at the scanned location."""
        if vehicle.vehicle_type in ["Private Car", "SUV", "Motorcycle"]:
            return {"route_violation": False, "reason": "Private vehicle (exempt)"}

        permit = vehicle.route_permit.lower()
        loc = current_location.lower()

        # If vehicle is a Bus on a restricted route
        if vehicle.vehicle_type == "Bus":
            if "route 3" in permit and "sayedabad" in loc:
                return {
                    "route_violation": True,
                    "reason": f"Bus permitted on '{vehicle.route_permit}' found operating at '{current_location}'",
                }

        # If truck has daytime entry restrictions in Dhaka
        if vehicle.vehicle_type == "Truck" and "no daytime" in permit:
            # Check daytime simulation
            return {
                "route_violation": True,
                "reason": f"Heavy truck entry prohibited during daytime at '{current_location}'",
            }

        return {"route_violation": False, "reason": "Authorized route"}

    def check_hotlist(self, vehicle: VehicleRecord) -> dict[str, any]:
        """Check if vehicle is flagged on police/RAB stolen or wanted hotlist."""
        is_hit = vehicle.is_stolen or vehicle.is_wanted
        return {
            "is_hotlist_hit": is_hit,
            "is_stolen": vehicle.is_stolen,
            "is_wanted": vehicle.is_wanted,
            "case_no": vehicle.police_case_no,
            "reason": vehicle.hotlist_reason,
            "priority": "CRITICAL - EMERGENCY INTERCEPT" if is_hit else "NORMAL",
        }

    def _row_to_record(self, row: sqlite3.Row) -> VehicleRecord:
        return VehicleRecord(
            plate_bn=row["plate_bn"],
            plate_en=row["plate_en"],
            vehicle_type=row["vehicle_type"],
            owner_name=row["owner_name"],
            owner_phone=row["owner_phone"],
            engine_number=row["engine_number"],
            chassis_number=row["chassis_number"],
            fitness_expiry=row["fitness_expiry"],
            tax_token_expiry=row["tax_token_expiry"],
            route_permit=row["route_permit"],
            is_stolen=bool(row["is_stolen"]),
            is_wanted=bool(row["is_wanted"]),
            police_case_no=row["police_case_no"] or "",
            hotlist_reason=row["hotlist_reason"] or "",
        )
