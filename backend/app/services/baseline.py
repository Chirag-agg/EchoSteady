import math
from typing import Tuple

from sqlmodel import Session, select
from app.db import UserBaselineStats

def process_and_get_zscore(
    db: Session, user_id: int, biomarker_name: str, new_value: float
) -> Tuple[float, bool]:
    """
    Updates Welford's online algorithm for the user's biomarker stats,
    and returns (z_score, is_baseline_established).
    If baseline is not established, returns (raw_value, False).
    """
    
    # 1. Fetch or initialize stats
    statement = select(UserBaselineStats).where(
        UserBaselineStats.user_id == user_id,
        UserBaselineStats.biomarker_name == biomarker_name
    )
    stats = db.exec(statement).first()
    
    if not stats:
        stats = UserBaselineStats(user_id=user_id, biomarker_name=biomarker_name)
        db.add(stats)
        
    # 2. Update Welford's stats
    stats.n += 1
    delta = new_value - stats.mean
    stats.mean += delta / stats.n
    delta2 = new_value - stats.mean
    stats.m2 += delta * delta2
    
    # We can commit right away so the next reading sees the updated stats
    db.commit()
    db.refresh(stats)
    
    # 3. Calculate stddev and z-score
    if stats.n < 2:
        return new_value, False
        
    # Sample variance
    variance = stats.m2 / (stats.n - 1)
    stddev = math.sqrt(variance)
    
    if stddev == 0.0:
        return 0.0, True
        
    z_score = (new_value - stats.mean) / stddev
    return z_score, True
