from fastapi import APIRouter

from app.models import RoomCreateResponse, RoomExistsResponse
from app.rooms import rooms

router = APIRouter(prefix="/api/rooms", tags=["rooms"])


from pydantic import BaseModel
from fastapi import Depends, HTTPException
from sqlmodel import Session
from app.db import get_session, SessionModel, User

class RoomCreateRequest(BaseModel):
    patient_id: int

@router.post("", response_model=RoomCreateResponse)
def create_room(
    request: RoomCreateRequest,
    db: Session = Depends(get_session)
) -> RoomCreateResponse:
    # Verify patient exists
    user = db.get(User, request.patient_id)
    if not user:
        raise HTTPException(status_code=404, detail="Patient not found")
        
    room = rooms.create(patient_id=request.patient_id)
    
    # Store session in DB
    db_session = SessionModel(user_id=request.patient_id, room_id=room.room_id)
    db.add(db_session)
    db.commit()
    db.refresh(db_session)
    
    room.session_id = db_session.id
    
    return RoomCreateResponse(room_id=room.room_id, created_at_ms=room.created_at_ms)


@router.get("/{room_id}", response_model=RoomExistsResponse)
def get_room(room_id: str) -> RoomExistsResponse:
    room = rooms.get(room_id)
    if room is None:
        return RoomExistsResponse(exists=False, created_at_ms=None)
    return RoomExistsResponse(exists=True, created_at_ms=room.created_at_ms)
