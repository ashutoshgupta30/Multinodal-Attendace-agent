import os
from datetime import datetime, timezone
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "attendance.db")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH}")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utc_now():
    return datetime.now(timezone.utc)


class Session(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, index=True)
    teacher_id = Column(String, index=True, default="teacher_1")
    course_name = Column(String, default="General Session")
    started_at = Column(DateTime, default=utc_now)
    ended_at = Column(DateTime, nullable=True)
    avg_engagement = Column(Float, default=0.0)
    status = Column(String, default="active")

    people = relationship("SessionPerson", back_populates="session", cascade="all, delete-orphan")
    metrics = relationship("PersonMetric", back_populates="session", cascade="all, delete-orphan")


class SessionPerson(Base):
    __tablename__ = "session_people"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), index=True)
    person_label = Column(String, index=True)
    attention_score = Column(Float, default=100.0)
    dominant_emotion = Column(String, default="neutral")
    first_seen = Column(DateTime, default=utc_now)
    last_seen = Column(DateTime, default=utc_now)

    session = relationship("Session", back_populates="people")


class PersonMetric(Base):
    __tablename__ = "person_metrics"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), index=True)
    person_id = Column(String, index=True, default="unknown")
    timestamp = Column(DateTime, default=utc_now, index=True)
    attention = Column(Float, default=0.0)
    emotion = Column(String, default="neutral")

    session = relationship("Session", back_populates="metrics")


def init_db():
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)
