from sqlalchemy import Column, Integer, String, DateTime
from sqlalchemy.ext.declarative import declarative_base
import datetime

Base = declarative_base()

class InputRecord(Base):
    __tablename__ = 'input_records'

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, nullable=False)
    image_path = Column(String, nullable=False)
    prediction = Column(String, nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    gradcam_image = Column(String, nullable=True)  # path to gradcam output image
