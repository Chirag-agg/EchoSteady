from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session, select
from pydantic import BaseModel

from app.db import get_session, User, SessionModel, UserBaselineStats

router = APIRouter(prefix="/api/users", tags=["users"])

class UserCreate(BaseModel):
    name: str

class ReportCreate(BaseModel):
    self_reported_mood: str | None = None
    self_reported_sleep: str | None = None
    triggers: str | None = None

@router.post("/")
def create_user(user: UserCreate, db: Session = Depends(get_session)):
    db_user = User(name=user.name)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@router.get("/{user_id}")
def get_user(user_id: int, db: Session = Depends(get_session)):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
        
    sessions = db.exec(select(SessionModel).where(SessionModel.user_id == user_id)).all()
    stats = db.exec(select(UserBaselineStats).where(UserBaselineStats.user_id == user_id)).all()
    
    return {
        "user": user,
        "sessions": sessions,
        "stats": stats
    }

@router.post("/{user_id}/sessions/{session_id}/report")
def submit_report(
    user_id: int,
    session_id: int,
    report: ReportCreate,
    db: Session = Depends(get_session)
):
    session = db.get(SessionModel, session_id)
    if not session or session.user_id != user_id:
        raise HTTPException(status_code=404, detail="Session not found")
        
    session.self_reported_mood = report.self_reported_mood
    session.self_reported_sleep = report.self_reported_sleep
    session.triggers = report.triggers
    
    db.add(session)
    db.commit()
    db.refresh(session)
    return session
