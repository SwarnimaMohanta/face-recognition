import sqlite3
import csv
import os
import hashlib
from datetime import date, datetime

DB_PATH = "database/attendance.db"
CSV_PATH = "attendance/attendance.csv"

os.makedirs("database", exist_ok=True)
os.makedirs("attendance", exist_ok=True)


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT DEFAULT 'General',
            registered_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS admins (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            password_hash BLOB NOT NULL,
            sec_question TEXT NOT NULL,
            sec_answer_hash BLOB NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT NOT NULL,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            method TEXT DEFAULT 'Face Recognition',
            UNIQUE(student_id, date)
        )
    """)
    conn.commit()
    conn.close()


def register_student(student_id, name, department="General"):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO students (student_id, name, department) VALUES (?, ?, ?)",
            (student_id, name, department)
        )
        conn.commit()
        return True
    except Exception as e:
        print(f"[DB] Register error: {e}")
        return False
    finally:
        conn.close()


def student_exists(student_id):
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM students WHERE student_id=?", (student_id,)).fetchone()
    conn.close()
    return row is not None


def get_all_students():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM students ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def mark_attendance(student_id, name, method="Face Recognition"):
    today = date.today().strftime("%Y-%m-%d")
    now = datetime.now().strftime("%H:%M:%S")
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO attendance (student_id, name, date, time, method) VALUES (?, ?, ?, ?, ?)",
            (student_id, name, today, now, method)
        )
        conn.commit()
        _export_to_csv(conn)
        _export_daily_report(conn, today)
        return "Marked", today, now
    except sqlite3.IntegrityError:
        return "Already Marked", today, now
    except Exception as e:
        print(f"[DB] Attendance error: {e}")
        return "Error", today, now
    finally:
        conn.close()


def get_today_attendance():
    today = date.today().strftime("%Y-%m-%d")
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attendance WHERE date=? ORDER BY time DESC", (today,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_attendance():
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM attendance ORDER BY date DESC, time DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def update_student(old_id, new_id, new_name, new_dept):
    """Update student details and fix attendance records too."""
    conn = get_connection()
    try:
        conn.execute("""
            UPDATE students SET student_id=?, name=?, department=?
            WHERE student_id=?
        """, (new_id, new_name, new_dept, old_id))
        conn.execute("""
            UPDATE attendance SET student_id=?, name=?
            WHERE student_id=?
        """, (new_id, new_name, old_id))
        conn.commit()
        return True
    except Exception as e:
        print(f"[DB] Update error: {e}")
        return False
    finally:
        conn.close()


def delete_student(student_id):
    """Delete student and their attendance records from DB."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM attendance WHERE student_id=?", (student_id,))
        conn.execute("DELETE FROM students WHERE student_id=?", (student_id,))
        conn.commit()
        return True
    except Exception as e:
        print(f"[DB] Delete error: {e}")
        return False
    finally:
        conn.close()


def get_absent_students(filter_date=None):
    """Returns list of students who did NOT mark attendance on given date."""
    if filter_date is None:
        filter_date = date.today().strftime("%Y-%m-%d")
    conn = get_connection()
    all_students = conn.execute(
        "SELECT student_id, name, department FROM students"
    ).fetchall()
    present_ids = set(row[0] for row in conn.execute(
        "SELECT student_id FROM attendance WHERE date=?", (filter_date,)
    ).fetchall())
    conn.close()
    return [
        {"student_id": s[0], "name": s[1], "department": s[2]}
        for s in all_students if s[0] not in present_ids
    ]


def get_date_stats(filter_date=None):
    """
    Returns stats for a specific date or all-time if filter_date is None.
    filter_date format: 'YYYY-MM-DD'
    """
    conn = get_connection()
    today = date.today().strftime("%Y-%m-%d")

    if filter_date:
        total   = conn.execute("SELECT COUNT(*) FROM attendance WHERE date=?", (filter_date,)).fetchone()[0]
        present = total   # same — all records on that date are present
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        conn.close()
        return {"date": filter_date, "present": present, "students": students}
    else:
        total    = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
        today_c  = conn.execute("SELECT COUNT(*) FROM attendance WHERE date=?", (today,)).fetchone()[0]
        students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        conn.close()
        return {"total": total, "today": today_c, "students": students}


def get_attendance_stats():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    today = date.today().strftime("%Y-%m-%d")
    today_count = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date=?", (today,)
    ).fetchone()[0]
    students = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    conn.close()
    return {"total": total, "today": today_count, "students": students}


def _export_daily_report(conn, report_date):
    """
    Save a date-wise attendance report to:
    attendance/reports/YYYY-MM-DD/attendance_YYYY-MM-DD.csv
    Also saves a summary txt file showing total present count.
    """
    try:
        rows = conn.execute(
            """SELECT student_id, name, date, time, method
               FROM attendance WHERE date=?
               ORDER BY time ASC""",
            (report_date,)
        ).fetchall()

        # Create date folder
        date_folder = os.path.join("attendance", "reports", report_date)
        os.makedirs(date_folder, exist_ok=True)

        # Save CSV
        csv_path = os.path.join(date_folder, f"attendance_{report_date}.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["#", "Student ID", "Name", "Date", "Time", "Method", "Status"])
            for i, row in enumerate(rows, 1):
                writer.writerow([i, row[0], row[1], row[2], row[3], row[4], "Present"])

        # Save summary TXT
        txt_path = os.path.join(date_folder, f"summary_{report_date}.txt")
        with open(txt_path, "w") as f:
            f.write(f"Attendance Report — {report_date}\n")
            f.write("=" * 40 + "\n")
            f.write(f"Total Present : {len(rows)}\n")
            f.write(f"Generated At  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 40 + "\n\n")
            for i, row in enumerate(rows, 1):
                f.write(f"{i}. {row[1]} ({row[0]})  —  {row[3]}  [{row[4]}]\n")

    except Exception as e:
        print(f"[CSV] Daily report error: {e}")


def _export_to_csv(conn):
    try:
        rows = conn.execute(
            "SELECT student_id, name, date, time, method FROM attendance ORDER BY date DESC, time DESC"
        ).fetchall()
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Student ID", "Name", "Date", "Time", "Method"])
            writer.writerows(rows)
    except Exception as e:
        print(f"[CSV] Export error: {e}")


def export_csv_manual():
    conn = get_connection()
    _export_to_csv(conn)
    # Regenerate all daily reports
    dates = conn.execute(
        "SELECT DISTINCT date FROM attendance ORDER BY date"
    ).fetchall()
    for (d,) in dates:
        _export_daily_report(conn, d)
    conn.close()
    return CSV_PATH


def _hash_value(value: str) -> bytes:
    salt = os.urandom(32)
    key = hashlib.pbkdf2_hmac('sha256', value.encode('utf-8'), salt, 100000)
    return salt + key


def _check_value(value: str, stored: bytes) -> bool:
    salt = stored[:32]
    key = stored[32:]
    return key == hashlib.pbkdf2_hmac('sha256', value.encode('utf-8'), salt, 100000)


def admin_exists() -> bool:
    conn = get_connection()
    row = conn.execute("SELECT 1 FROM admins LIMIT 1").fetchone()
    conn.close()
    return row is not None


def create_admin(username: str, password: str, sec_question: str, sec_answer: str) -> bool:
    conn = get_connection()
    try:
        conn.execute("DELETE FROM admins")
        conn.execute(
            "INSERT INTO admins (username, password_hash, sec_question, sec_answer_hash) VALUES (?, ?, ?, ?)",
            (username, _hash_value(password), sec_question, _hash_value(sec_answer.lower()))
        )
        conn.commit()
        return True
    except Exception as e:
        print(f"[DB] Create admin error: {e}")
        return False
    finally:
        conn.close()


def verify_admin(username: str, password: str) -> bool:
    conn = get_connection()
    row = conn.execute("SELECT password_hash FROM admins WHERE username=?", (username,)).fetchone()
    conn.close()
    if row is None:
        return False
    return _check_value(password, row["password_hash"])


def get_admin_security() -> dict | None:
    conn = get_connection()
    row = conn.execute("SELECT sec_question, sec_answer_hash FROM admins LIMIT 1").fetchone()
    conn.close()
    if row is None:
        return None
    return {"sec_question": row["sec_question"], "sec_answer_hash": row["sec_answer_hash"]}


def verify_security_answer(answer: str) -> bool:
    data = get_admin_security()
    if data is None:
        return False
    return _check_value(answer.lower(), data["sec_answer_hash"])


def update_admin_password(new_password: str) -> bool:
    conn = get_connection()
    try:
        conn.execute("UPDATE admins SET password_hash=?", (_hash_value(new_password),))
        conn.commit()
        return True
    except Exception as e:
        print(f"[DB] Update password error: {e}")
        return False
    finally:
        conn.close()


init_db()