import sqlite3
from pathlib import Path
from werkzeug.security import generate_password_hash, check_password_hash

DB_PATH = Path("road_damage_app.db")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cursor = conn.cursor()
    
    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Inspections table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            filename TEXT NOT NULL,
            input_image TEXT NOT NULL,
            output_image TEXT NOT NULL,
            damage_counts TEXT NOT NULL,
            total_damages INTEGER NOT NULL,
            severity TEXT NOT NULL,
            highest_conf REAL NOT NULL,
            recommendation TEXT NOT NULL,
            detections_json TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    
    # Create default demo user if not exists
    cursor.execute("SELECT id FROM users WHERE username = ?", ("demo_inspector",))
    if not cursor.fetchone():
        pwd_hash = generate_password_hash("admin123")
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            ("demo_inspector", "inspector@roaddamage.ai", pwd_hash)
        )
        print("Default user created: demo_inspector / admin123")
    
    conn.commit()
    conn.close()

def register_user(username, email, password):
    conn = get_db()
    cursor = conn.cursor()
    try:
        pwd_hash = generate_password_hash(password)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)",
            (username.strip(), email.strip().lower(), pwd_hash)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return True, user_id, "Registration successful! You can now log in."
    except sqlite3.IntegrityError as e:
        err = str(e)
        if "users.username" in err:
            return False, None, "Username already exists. Please choose another."
        elif "users.email" in err:
            return False, None, "Email address is already registered."
        return False, None, "Username or Email already registered."
    finally:
        conn.close()

def authenticate_user(username_or_email, password):
    conn = get_db()
    cursor = conn.cursor()
    ident = username_or_email.strip()
    cursor.execute(
        "SELECT * FROM users WHERE username = ? OR email = ?",
        (ident, ident.lower())
    )
    user = cursor.fetchone()
    conn.close()
    
    if user and check_password_hash(user["password_hash"], password):
        return True, dict(user)
    return False, None

def save_inspection(user_id, filename, input_image, output_image, damage_counts,
                    total_damages, severity, highest_conf, recommendation, detections_json):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO inspections (
            user_id, filename, input_image, output_image, damage_counts,
            total_damages, severity, highest_conf, recommendation, detections_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id, filename, input_image, output_image, damage_counts,
        total_damages, severity, highest_conf, recommendation, detections_json
    ))
    conn.commit()
    ins_id = cursor.lastrowid
    conn.close()
    return ins_id

def get_inspection(inspection_id, user_id=None):
    conn = get_db()
    cursor = conn.cursor()
    if user_id:
        cursor.execute(
            "SELECT i.*, u.username, u.email FROM inspections i JOIN users u ON i.user_id = u.id WHERE i.id = ? AND i.user_id = ?",
            (inspection_id, user_id)
        )
    else:
        cursor.execute(
            "SELECT i.*, u.username, u.email FROM inspections i JOIN users u ON i.user_id = u.id WHERE i.id = ?",
            (inspection_id,)
        )
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_user_inspections(user_id, limit=20):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM inspections WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")

