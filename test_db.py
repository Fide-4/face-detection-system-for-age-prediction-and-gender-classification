import os
import sqlite3
from datetime import datetime
from dotenv import load_dotenv
import mysql.connector
from mysql.connector import Error

# Load environment variables
load_dotenv()

# Database configuration from .env
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'user': os.getenv('DB_USER', 'root'),
    'password': os.getenv('DB_PASSWORD', ''),
    'database': os.getenv('DB_NAME', 'age_gender_detection'),
    'port': int(os.getenv('DB_PORT', 3306))
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SQLITE_DB_PATH = os.path.join(BASE_DIR, 'detections.db')
VIDEO_FOLDER = os.path.join(BASE_DIR, 'recorded_videos')
DB_TYPE = None


def adapt_query(query):
    return query.replace('%s', '?') if DB_TYPE == 'sqlite' else query


def get_existing_video_names():
    try:
        return {
            f for f in os.listdir(VIDEO_FOLDER)
            if f.lower().endswith(('.avi', '.mp4'))
        }
    except Exception:
        return set()


def remove_stale_detections():
    """Remove detection records whose video no longer exists."""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return

        cursor = conn.cursor()
        cursor.execute(adapt_query('SELECT id, video_path FROM detections'))
        rows = cursor.fetchall()

        valid_names = get_existing_video_names()
        stale_ids = []
        for detection_id, video_path in rows:
            if not video_path or os.path.basename(video_path) not in valid_names:
                stale_ids.append(detection_id)

        if stale_ids:
            placeholders = ','.join(['?'] * len(stale_ids)) if DB_TYPE == 'sqlite' else ','.join(['%s'] * len(stale_ids))
            query = adapt_query(f'DELETE FROM detections WHERE id IN ({placeholders})')
            cursor.execute(query, stale_ids)
            conn.commit()

        cursor.close()
        conn.close()
    except Error as e:
        print(f"Error removing stale detections: {e}")


def get_sqlite_connection():
    try:
        conn = sqlite3.connect(SQLITE_DB_PATH, check_same_thread=False)
        return conn
    except sqlite3.Error as e:
        print(f"Error connecting to SQLite: {e}")
        return None


def get_mysql_connection():
    try:
        # First, try to connect to the database
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        if "Unknown database" in str(e):
            # Database doesn't exist, create it
            try:
                temp_config = DB_CONFIG.copy()
                del temp_config['database']
                conn = mysql.connector.connect(**temp_config)
                cursor = conn.cursor()
                cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
                conn.commit()
                cursor.close()
                conn.close()
                # Now connect to the created database
                conn = mysql.connector.connect(**DB_CONFIG)
                return conn
            except Error as e2:
                print(f"Error creating database: {e2}")
                return None
        else:
            print(f"Error connecting to MySQL: {e}")
            return None


def get_db_connection():
    global DB_TYPE
    if DB_TYPE == 'sqlite':
        return get_sqlite_connection()
    if DB_TYPE == 'mysql':
        conn = get_mysql_connection()
        if conn:
            return conn
        DB_TYPE = 'sqlite'
        print("MySQL connection failed, falling back to SQLite")
        return get_sqlite_connection()

    conn = get_mysql_connection()
    if conn:
        DB_TYPE = 'mysql'
        print("Using MySQL database")
        return conn

    DB_TYPE = 'sqlite'
    print("MySQL not available, using SQLite database")
    return get_sqlite_connection()

def create_tables():
    """Create database tables if they don't exist"""
    try:
        # First determine DB type
        global DB_TYPE
        temp_conn = get_mysql_connection()
        if temp_conn:
            DB_TYPE = 'mysql'
            temp_conn.close()
        else:
            DB_TYPE = 'sqlite'
        
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return
        
        cursor = conn.cursor()
        
        if DB_TYPE == 'sqlite':
            # SQLite syntax
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    video_path TEXT,
                    gender TEXT,
                    age TEXT,
                    gender_confidence REAL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_created_at ON detections(created_at)')
        else:
            # MySQL syntax
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detections (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    video_path VARCHAR(255),
                    gender VARCHAR(50),
                    age VARCHAR(50),
                    gender_confidence FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            try:
                cursor.execute('CREATE INDEX idx_created_at ON detections(created_at)')
            except Exception:
                pass  # Index might already exist
        
        conn.commit()
        cursor.close()
        conn.close()
        remove_stale_detections()
        print(f"Database tables created successfully using {DB_TYPE}")
    except Exception as e:
        print(f"Error creating database tables: {e}")

def insert_detection(timestamp, video_path, gender, age, gender_confidence):
    """Insert a detection record into the database"""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return
        
        cursor = conn.cursor()
        
        query = adapt_query('''
            INSERT INTO detections (timestamp, video_path, gender, age, gender_confidence)
            VALUES (%s, %s, %s, %s, %s)
        ''')
        cursor.execute(query, (timestamp, video_path, gender, age, gender_confidence))
        
        conn.commit()
        cursor.close()
        conn.close()
    except Error as e:
        print(f"Error inserting detection: {e}")

def get_all_detections(existing_only=False):
    """Retrieve all detection records from the database."""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return []
        
        cursor = conn.cursor()
        
        query = adapt_query('SELECT * FROM detections ORDER BY created_at DESC')
        cursor.execute(query)
        records = cursor.fetchall()
        
        cursor.close()
        conn.close()

        if existing_only:
            valid_names = get_existing_video_names()
            records = [r for r in records if r[2] and os.path.basename(r[2]) in valid_names]

        return records
    except Error as e:
        print(f"Error retrieving detections: {e}")
        return []


def get_gender_totals(existing_only=False):
    """Retrieve total Male and Female detection counts."""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return {'Male': 0, 'Female': 0, 'Unknown': 0}

        cursor = conn.cursor()
        cursor.execute(adapt_query('SELECT gender, video_path FROM detections'))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        totals = {'Male': 0, 'Female': 0, 'Unknown': 0}
        valid_names = get_existing_video_names() if existing_only else None
        for gender, video_path in rows:
            if existing_only and video_path:
                if os.path.basename(video_path) not in valid_names:
                    continue
            if gender in totals:
                totals[gender] += 1
            else:
                totals[gender] = totals.get(gender, 0) + 1
        return totals
    except Error as e:
        print(f"Error retrieving gender totals: {e}")
        return {'Male': 0, 'Female': 0, 'Unknown': 0}


def get_detections_by_date(date):
    """Retrieve detection records for a specific date"""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return []
        
        cursor = conn.cursor()
        
        query = adapt_query('''
            SELECT * FROM detections 
            WHERE DATE(created_at) = %s
            ORDER BY created_at DESC
        ''')
        cursor.execute(query, (date,))
        records = cursor.fetchall()
        
        cursor.close()
        conn.close()
        return records
    except Error as e:
        print(f"Error retrieving detections by date: {e}")
        return []

def delete_detection(detection_id):
    """Delete a detection record by ID"""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return
        
        cursor = conn.cursor()
        
        query = adapt_query('DELETE FROM detections WHERE id = %s')
        cursor.execute(query, (detection_id,))
        
        conn.commit()
        cursor.close()
        conn.close()
    except Error as e:
        print(f"Error deleting detection: {e}")

def clear_all_detections():
    """Clear all detection records from the database"""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return
        cursor = conn.cursor()
        
        query = adapt_query('DELETE FROM detections')
        cursor.execute(query)
        
        conn.commit()
        cursor.close()
        conn.close()
        print("All detections cleared")
    except Error as e:
        print(f"Error clearing detections: {e}")


def get_detection_summary():
    """Retrieve a summary of detections grouped by video and gender"""
    try:
        conn = get_db_connection()
        if conn is None:
            print("Failed to connect to database")
            return {
                'by_video': {},
                'overall': {'Male': 0, 'Female': 0, 'Unknown': 0},
                'total_videos': 0,
                'total_detections': 0,
                'most_recorded_gender': None
            }

        cursor = conn.cursor()
        cursor.execute('''
            SELECT video_path, gender, COUNT(*)
            FROM detections
            GROUP BY video_path, gender
        ''')
        rows = cursor.fetchall()

        cursor.close()
        conn.close()

        summary = {}
        overall = {'Male': 0, 'Female': 0, 'Unknown': 0}
        video_names = set()
        valid_names = get_existing_video_names()

        for video_path, gender, count in rows:
            if video_path:
                video_name = os.path.basename(video_path)
            else:
                video_name = 'Unknown'

            if video_name not in valid_names:
                continue

            video_names.add(video_name)
            if video_name not in summary:
                summary[video_name] = {'Male': 0, 'Female': 0, 'Unknown': 0}
            if gender in summary[video_name]:
                summary[video_name][gender] = count
            else:
                summary[video_name][gender] = count

            if gender in overall:
                overall[gender] += count
            else:
                overall[gender] = overall.get(gender, 0) + count

        total_detections = sum(overall.values())
        total_videos = len(video_names)

        if overall['Male'] == overall['Female']:
            most = 'Tie'
        else:
            most = 'Male' if overall['Male'] > overall['Female'] else 'Female'

        return {
            'by_video': summary,
            'overall': overall,
            'total_videos': total_videos,
            'total_detections': total_detections,
            'most_recorded_gender': most
        }
    except Error as e:
        print(f"Error retrieving detection summary: {e}")
        return {
            'by_video': {},
            'overall': {'Male': 0, 'Female': 0, 'Unknown': 0},
            'total_videos': 0,
            'total_detections': 0,
            'most_recorded_gender': None
        }
