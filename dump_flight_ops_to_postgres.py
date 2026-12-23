"""
Dumps the Flight Ops Excel workbook (airlines, airports, aircraft, flights,
ops_notes, eval_questions) into PostgreSQL with relational primary & foreign keys.

Usage:
  python dump_flight_ops_to_postgres.py "postgresql://user:password@host:port/database"
"""

import os
import sys

try:
    import psycopg
    def _connect(dsn: str):
        return psycopg.connect(dsn, autocommit=True)
except ImportError:
    import psycopg2
    def _connect(dsn: str):
        c = psycopg2.connect(dsn)
        c.autocommit = True
        return c


DDL = """
DROP TABLE IF EXISTS eval_questions CASCADE;
DROP TABLE IF EXISTS ops_notes CASCADE;
DROP TABLE IF EXISTS flights CASCADE;
DROP TABLE IF EXISTS aircraft CASCADE;
DROP TABLE IF EXISTS airports CASCADE;
DROP TABLE IF EXISTS airlines CASCADE;

CREATE TABLE airlines (
    carrier_cd VARCHAR(10) PRIMARY KEY,
    carrier_name VARCHAR(100) NOT NULL,
    alliance VARCHAR(50),
    primary_hub VARCHAR(10),
    sla_ontime_target_pct INT NOT NULL
);

CREATE TABLE airports (
    iata_code VARCHAR(10) PRIMARY KEY,
    city VARCHAR(100) NOT NULL,
    region VARCHAR(50) NOT NULL,
    weather_status VARCHAR(100) NOT NULL
);

CREATE TABLE aircraft (
    tail_no VARCHAR(20) PRIMARY KEY,
    airline_cd VARCHAR(10) NOT NULL REFERENCES airlines(carrier_cd),
    model VARCHAR(100) NOT NULL,
    seat_capacity INT NOT NULL,
    min_turnaround_min INT NOT NULL,
    maintenance_status VARCHAR(50) NOT NULL
);

CREATE TABLE flights (
    flight_id VARCHAR(20) PRIMARY KEY,
    flight_no VARCHAR(20) NOT NULL,
    carrier_cd VARCHAR(10) NOT NULL REFERENCES airlines(carrier_cd),
    tail_no VARCHAR(20) NOT NULL REFERENCES aircraft(tail_no),
    orig_iata VARCHAR(10) NOT NULL REFERENCES airports(iata_code),
    dest_iata VARCHAR(10) NOT NULL REFERENCES airports(iata_code),
    dep_hour INT NOT NULL,
    dep_delay_min INT NOT NULL,
    distance_mi INT NOT NULL,
    gate VARCHAR(20) NOT NULL,
    cancelled BOOLEAN NOT NULL,
    prev_flight_id VARCHAR(20) REFERENCES flights(flight_id)
);

CREATE TABLE ops_notes (
    note_id VARCHAR(20) PRIMARY KEY,
    ref_type VARCHAR(30) NOT NULL,
    ref_id VARCHAR(20) NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    note_text TEXT NOT NULL
);

CREATE TABLE eval_questions (
    q_id VARCHAR(20) PRIMARY KEY,
    question TEXT NOT NULL,
    trap_tested TEXT,
    expected_logic TEXT,
    ground_truth_answer TEXT
);
"""

AIRLINES = [
    ("DL", "Delta Air Lines", "SkyTeam", "ATL", 82),
    ("UA", "United Airlines", "Star Alliance", "ORD", 80),
    ("AA", "American Airlines", "oneworld", "DFW", 80),
    ("AS", "Alaska Airlines", "oneworld", "SEA", 84),
    ("B6", "JetBlue Airways", None, "JFK", 78),
]

AIRPORTS = [
    ("ATL", "Atlanta", "Southeast", "Normal"),
    ("ORD", "Chicago", "Midwest", "Thunderstorm Watch"),
    ("DFW", "Dallas", "South", "Normal"),
    ("JFK", "New York", "Northeast", "Fog Advisory"),
    ("LAX", "Los Angeles", "West", "Normal"),
    ("SFO", "San Francisco", "West", "Marine Layer"),
    ("SEA", "Seattle", "West", "Normal"),
    ("DEN", "Denver", "Mountain", "Snow Squall"),
]

AIRCRAFT = [
    ("N101DL", "DL", "Airbus A321neo", 194, 45, "Active"),
    ("N102DL", "DL", "Boeing 737-900", 180, 40, "Active"),
    ("N201UA", "UA", "Boeing 737 MAX 8", 166, 45, "Active"),
    ("N202UA", "UA", "Airbus A320", 150, 40, "Active"),
    ("N301AA", "AA", "Boeing 737-800", 172, 45, "Active"),
    ("N302AA", "AA", "Airbus A321", 190, 50, "Inspection Due"),
    ("N401AS", "AS", "Boeing 737 MAX 9", 178, 40, "Active"),
    ("N402AS", "AS", "Boeing 737-900ER", 178, 40, "Active"),
    ("N501B6", "B6", "Airbus A320", 162, 40, "Active"),
    ("N502B6", "B6", "Airbus A321LR", 138, 50, "Active"),
]

FLIGHTS = [
    ("FL001", "UA201", "UA", "N201UA", "ORD", "DEN", 7, 92, 888, "B4", False, None),
    ("FL002", "UA202", "UA", "N201UA", "DEN", "LAX", 11, 78, 862, "A14", False, "FL001"),
    ("FL003", "UA203", "UA", "N201UA", "LAX", "SFO", 15, 64, 337, "C7", False, "FL002"),
    ("FL004", "UA204", "UA", "N201UA", "SFO", "SEA", 20, 135, 679, "D2", True, "FL003"),
    ("FL005", "DL110", "DL", "N101DL", "JFK", "ATL", 6, 68, 760, "T4-12", False, None),
    ("FL006", "DL111", "DL", "N101DL", "ATL", "DFW", 10, 42, 731, "A9", False, "FL005"),
    ("FL007", "DL112", "DL", "N101DL", "DFW", "DEN", 14, 18, 641, "E5", False, "FL006"),
    ("FL008", "DL113", "DL", "N101DL", "DEN", "ATL", 18, -4, 1199, "C12", False, "FL007"),
    ("FL009", "AA305", "AA", "N302AA", "DFW", "ORD", 8, 85, 802, "C19", False, None),
    ("FL010", "AA306", "AA", "N302AA", "ORD", "JFK", 13, 110, 740, "H6", False, "FL009"),
    ("FL011", "AA307", "AA", "N302AA", "JFK", "LAX", 21, 145, 2475, "T8-4", True, "FL010"),
    ("FL012", "AS410", "AS", "N401AS", "SEA", "SFO", 6, -6, 679, "N8", False, None),
    ("FL013", "AS411", "AS", "N401AS", "SFO", "LAX", 9, -3, 337, "D9", False, "FL012"),
    ("FL014", "AS412", "AS", "N401AS", "LAX", "SEA", 13, 4, 954, "T6-62", False, "FL013"),
    ("FL015", "AS413", "AS", "N401AS", "SEA", "DEN", 18, 11, 1024, "N3", False, "FL014"),
    ("FL016", "B6501", "B6", "N501B6", "JFK", "SFO", 7, 54, 2586, "T5-9", False, None),
    ("FL017", "B6502", "B6", "N501B6", "SFO", "LAX", 14, 22, 337, "A4", False, "FL016"),
    ("FL018", "B6503", "B6", "N501B6", "LAX", "JFK", 21, 74, 2475, "T5-52", False, "FL017"),
    ("FL019", "DL140", "DL", "N102DL", "ATL", "LAX", 7, -5, 1946, "B18", False, None),
    ("FL020", "DL141", "DL", "N102DL", "LAX", "SEA", 12, 0, 954, "T3-31", False, "FL019"),
    ("FL021", "DL142", "DL", "N102DL", "SEA", "ORD", 16, 14, 1721, "A7", False, "FL020"),
    ("FL022", "DL143", "DL", "N102DL", "ORD", "ATL", 22, 95, 606, "M11", True, "FL021"),
    ("FL023", "UA250", "UA", "N202UA", "DEN", "ORD", 6, 72, 888, "B22", False, None),
    ("FL024", "UA251", "UA", "N202UA", "ORD", "JFK", 11, 58, 740, "B8", False, "FL023"),
    ("FL025", "UA252", "UA", "N202UA", "JFK", "SFO", 16, 35, 2586, "T7-3", False, "FL024"),
    ("FL026", "UA253", "UA", "N202UA", "SFO", "DEN", 21, 19, 967, "F11", False, "FL025"),
    ("FL027", "AA320", "AA", "N301AA", "DFW", "ATL", 6, -7, 731, "A21", False, None),
    ("FL028", "AA321", "AA", "N301AA", "ATL", "JFK", 10, 5, 760, "T-4", False, "FL027"),
    ("FL029", "AA322", "AA", "N301AA", "JFK", "DFW", 15, 12, 1391, "T8-11", False, "FL028"),
    ("FL030", "AA323", "AA", "N301AA", "DFW", "LAX", 20, -2, 1235, "C8", False, "FL029"),
    ("FL031", "AS440", "AS", "N402AS", "SEA", "DEN", 8, 8, 1024, "C16", False, None),
    ("FL032", "AS441", "AS", "N402AS", "DEN", "LAX", 13, 66, 862, "A32", False, "FL031"),
    ("FL033", "AS442", "AS", "N402AS", "LAX", "SFO", 17, 29, 337, "T6-64", False, "FL032"),
    ("FL034", "AS443", "AS", "N402AS", "SFO", "SEA", 21, 10, 679, "D14", False, "FL033"),
    ("FL035", "B6520", "B6", "N502B6", "JFK", "LAX", 8, 25, 2475, "T5-14", False, None),
    ("FL036", "B6521", "B6", "N502B6", "LAX", "SEA", 14, -4, 954, "T5-54", False, "FL035"),
    ("FL037", "B6522", "B6", "N502B6", "SEA", "JFK", 20, 0, 2421, "A10", True, "FL036"),
    ("FL038", "DL180", "DL", "N101DL", "ATL", "SFO", 21, 82, 2139, "B12", False, None),
    ("FL039", "UA280", "UA", "N202UA", "ORD", "LAX", 9, 45, 1745, "B6", False, None),
    ("FL040", "AA380", "AA", "N301AA", "LAX", "DFW", 7, -8, 1235, "T4-42", False, None),
    ("FL041", "AS480", "AS", "N401AS", "SFO", "ORD", 22, 63, 1846, "D6", False, None),
    ("FL042", "B6580", "B6", "N501B6", "JFK", "DEN", 12, 15, 1626, "T5-2", False, None),
    ("FL043", "DL185", "DL", "N102DL", "DFW", "JFK", 11, 0, 1391, "E12", False, None),
    ("FL044", "UA285", "UA", "N201UA", "SFO", "ORD", 5, -9, 1846, "F3", False, None),
    ("FL045", "AA385", "AA", "N302AA", "DEN", "DFW", 22, 71, 641, "C28", False, None),
]

OPS_NOTES = [
    ("NOTE01", "AIRPORT", "ORD", "2026-12-20 06:45", "Ground stop issued at ORD due to severe thunderstorm cell; departures from B-gates held up to 75 minutes."),
    ("NOTE02", "FLIGHT", "FL001", "2026-12-20 07:30", "UA201 (N201UA) held at Gate B4 during ORD thunderstorm ground stop; departed 92 mins late."),
    ("NOTE03", "FLIGHT", "FL002", "2026-12-20 11:20", "Late inbound aircraft N201UA from FL001 breached 45-min turnaround window at DEN; FL002 delayed 78 mins."),
    ("NOTE04", "FLIGHT", "FL003", "2026-12-20 15:10", "Cascading late arrival of N201UA from FL002 caused 64-min departure delay at LAX."),
    ("NOTE05", "FLIGHT", "FL004", "2026-12-20 19:50", "Flight crew hit FAA duty-time limit at SFO after 3 consecutive delays on N201UA; FL004 cancelled."),
    ("NOTE06", "AIRPORT", "JFK", "2026-12-20 05:50", "Low visibility fog advisory at JFK; ATC spacing departures by 15-minute intervals."),
    ("NOTE07", "FLIGHT", "FL005", "2026-12-20 06:40", "DL110 delayed 68 mins at JFK due to fog ATC flow control."),
    ("NOTE08", "AIRCRAFT", "N302AA", "2026-12-20 07:55", "Hydraulic pressure sensor alert on N302AA at DFW prior to FL009; maintenance inspection required."),
    ("NOTE09", "FLIGHT", "FL009", "2026-12-20 09:15", "Maintenance sign-off for N302AA completed late; FL009 departed DFW 85 mins behind schedule."),
    ("NOTE10", "FLIGHT", "FL011", "2026-12-20 20:30", "AA307 (N302AA) cancelled at JFK due to combined inbound delay from FL010 and overnight curfew risk at LAX."),
    ("NOTE11", "AIRPORT", "DEN", "2026-12-20 06:10", "Snow squall at DEN requiring mandatory wing de-icing for all morning and midday departures."),
    ("NOTE12", "FLIGHT", "FL023", "2026-12-20 06:50", "UA250 queued 60 mins at DEN de-icing pad; departed 72 mins late."),
    ("NOTE13", "FLIGHT", "FL032", "2026-12-20 13:45", "AS441 delayed 66 mins at DEN awaiting de-icing truck availability."),
    ("NOTE14", "FLIGHT", "FL022", "2026-12-20 21:40", "DL143 cancelled at ORD after renewed evening thunderstorm cell closed runway 28R."),
    ("NOTE15", "FLIGHT", "FL037", "2026-12-20 19:15", "B6522 cancelled proactively at SEA due to JFK overnight gate congestion; logged 0 delay mins."),
]

EVAL_QUESTIONS = [
    ("Q1", "Which carrier has the worst average departure delay?", "Synonym (carrier -> carrier_cd) + KPI Rule (exclude cancelled)", "JOIN flights & airlines, WHERE cancelled = False, GROUP BY carrier_name, ORDER BY AVG(dep_delay_min) DESC", "United Airlines (UA): 50.44 min avg (excluding cancelled flights)"),
    ("Q2", "What percentage of active flights are officially delayed under FAA rules?", "Domain Rule (FAA delayed = dep_delay_min > 15, not > 0) + exclude cancelled", "Filter cancelled = False; compute COUNT(dep_delay_min > 15) / COUNT(*)", "22 of 41 active flights (53.7%)"),
    ("Q3", "Which late-night flights experienced severe delays?", "Semantic Buckets (late_night = dep_hour >= 20, severe = dep_delay_min > 60, active only)", "Filter cancelled = False AND dep_hour >= 20 AND dep_delay_min > 60", "4 flights: FL018, FL038, FL041, FL045"),
    ("Q4", "What was the root cause of flight FL004 being cancelled?", "Multi-hop KG traversal (prev_flight_id chain) + unstructured ops_notes", "Traverse FL004 <- FL003 <- FL002 <- FL001 + read NOTE01, NOTE02, NOTE05", "ORD thunderstorm ground stop (NOTE01/NOTE02) -> FL001 (+92m) -> FL002 (+78m) -> FL003 (+64m) -> FL004 cancelled due to crew FAA duty-time limit (NOTE05)"),
    ("Q5", "Did any aircraft with an 'Inspection Due' status have a cancelled flight?", "Multi-table Join (aircraft -> flights) + status filter", "JOIN aircraft ON tail_no WHERE maintenance_status = 'Inspection Due' AND cancelled = True", "N302AA (American Airlines) -> cancelled flight FL011 (AA307)"),
    ("Q6", "How many flights were cancelled, and how do they distort average delay?", "Data-trap awareness (cancelled rows carry non-zero dep_delay_min)", "Compare AVG(dep_delay_min) with vs. without cancelled = False", "4 cancelled flights (FL004, FL011, FL022, FL037). Including them inflates avg delay from 31.78 min to 37.29 min."),
    ("Q7", "Which active flights departing from airports with weather alerts had severe delays?", "Multi-table Join (flights -> airports) + semantic filter (weather_status != 'Normal', >60m)", "JOIN airports ON orig_iata = iata_code WHERE weather_status != 'Normal' AND cancelled = False AND dep_delay_min > 60", "8 flights: FL001, FL002, FL005, FL010, FL023, FL032, FL041, FL045 (from DEN, JFK, ORD, SFO)"),
    ("Q8", "Which airlines met their on-time SLA target?", "Multi-table Join + FAA on-time rule (<= 15 min) + SLA comparison", "Compute active flights with dep_delay_min <= 15 per carrier and compare to airlines.sla_ontime_target_pct", "None"),
]


def main():
    dsn = sys.argv[1] if len(sys.argv) > 1 else os.getenv("POSTGRES_URL") or os.getenv("DATABASE_URL")
    if not dsn:
        print('Usage: python dump_flight_ops_to_postgres.py "postgresql://user:password@host:port/database"')
        sys.exit(1)

    conn = _connect(dsn)
    try:
        cur = conn.cursor()
        for stmt in [s.strip() for s in DDL.split(";") if s.strip()]:
            cur.execute(stmt)

        cur.executemany(
            "INSERT INTO airlines (carrier_cd, carrier_name, alliance, primary_hub, sla_ontime_target_pct) VALUES (%s, %s, %s, %s, %s)",
            AIRLINES,
        )
        cur.executemany(
            "INSERT INTO airports (iata_code, city, region, weather_status) VALUES (%s, %s, %s, %s)",
            AIRPORTS,
        )
        cur.executemany(
            "INSERT INTO aircraft (tail_no, airline_cd, model, seat_capacity, min_turnaround_min, maintenance_status) VALUES (%s, %s, %s, %s, %s, %s)",
            AIRCRAFT,
        )
        cur.executemany(
            "INSERT INTO flights (flight_id, flight_no, carrier_cd, tail_no, orig_iata, dest_iata, dep_hour, dep_delay_min, distance_mi, gate, cancelled, prev_flight_id) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            FLIGHTS,
        )
        cur.executemany(
            "INSERT INTO ops_notes (note_id, ref_type, ref_id, timestamp, note_text) VALUES (%s, %s, %s, %s, %s)",
            OPS_NOTES,
        )
        cur.executemany(
            "INSERT INTO eval_questions (q_id, question, trap_tested, expected_logic, ground_truth_answer) VALUES (%s, %s, %s, %s, %s)",
            EVAL_QUESTIONS,
        )
        print(
            f"Successfully dumped Flight Ops workbook to PostgreSQL: "
            f"{len(AIRLINES)} airlines, {len(AIRPORTS)} airports, {len(AIRCRAFT)} aircraft, "
            f"{len(FLIGHTS)} flights, {len(OPS_NOTES)} ops_notes, {len(EVAL_QUESTIONS)} eval_questions."
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
