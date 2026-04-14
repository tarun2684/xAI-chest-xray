# Example usage of the PostgreSQL connection utility

from backend.db import get_db, init_db
from backend.models import InputRecord
from sqlalchemy import text

def test_postgres_connection():
    for db in get_db():
        result = db.execute(text("SELECT version();"))
        print("PostgreSQL version:", result.fetchone()[0])

def store_sample_input():
    for db in get_db():
        record = InputRecord(
            username="testuser",
            image_path="/uploads/xray1.png",
            prediction="Normal",
            gradcam_image="/uploads/gradcam_xray1.png"
        )
        db.add(record)
        db.commit()
        print("Sample input stored with ID:", record.id)

if __name__ == "__main__":
    init_db()
    test_postgres_connection()
    store_sample_input()
