import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from backend.models import Base

# Read database connection info from environment variables
DB_USER = os.getenv('POSTGRES_USER', 'your_user')
DB_PASSWORD = os.getenv('POSTGRES_PASSWORD', 'your_password')
DB_HOST = os.getenv('POSTGRES_HOST', 'localhost')
DB_PORT = os.getenv('POSTGRES_PORT', '5432')
DB_NAME = os.getenv('POSTGRES_DB', 'your_db')

DATABASE_URL = "postgresql+psycopg2://postgres:12345@localhost:5432/xai_db"


# Create SQLAlchemy engine and session factory
engine = create_engine(DATABASE_URL, echo=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create tables if they do not exist
def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
