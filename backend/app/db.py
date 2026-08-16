import datetime
from typing import Optional
from sqlalchemy import Index

from sqlmodel import Field, Session, SQLModel, create_engine, select

sqlite_file_name = "database.db"
sqlite_url = f"sqlite:///{sqlite_file_name}"

engine = create_engine(sqlite_url, echo=False)

def init_db():
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        if not session.get(User, 1):
            demo_user = User(id=1, name="Demo Patient")
            session.add(demo_user)
            session.commit()

def get_session():
    with Session(engine) as session:
        yield session

class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    created_at: datetime.datetime = Field(default_factory=lambda: datetime.datetime.now(datetime.UTC))

class SessionModel(SQLModel, table=True):
    __tablename__ = "session"
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(index=True)
    room_id: str = Field(index=True)
    created_at: datetime.datetime = Field(default_factory=lambda: datetime.datetime.now(datetime.UTC))
    self_reported_mood: Optional[str] = None
    self_reported_sleep: Optional[str] = None
    triggers: Optional[str] = None

class BiomarkerReading(SQLModel, table=True):
    __table_args__ = (
        Index("ix_biomarkerreading_user_id_name_ts", "user_id", "biomarker_name", "timestamp"),
    )
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: int
    user_id: int = Field(index=True)
    timestamp: datetime.datetime = Field(default_factory=lambda: datetime.datetime.now(datetime.UTC))
    biomarker_name: str
    value: float

class UserBaselineStats(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    user_id: int = Field(index=True)
    biomarker_name: str
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
