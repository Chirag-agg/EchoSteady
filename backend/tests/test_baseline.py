from sqlmodel import Session, SQLModel, create_engine, select
from app.services.baseline import process_and_get_zscore
from app.db import UserBaselineStats

def test_welfords_algorithm():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    
    with Session(engine) as db:
        user_id = 1
        biomarker = "distress"
        
        # Test 1: n=1, should return raw value and is_established=False
        z1, is_est1 = process_and_get_zscore(db, user_id, biomarker, 10.0)
        assert is_est1 is False
        assert z1 == 10.0
        
        # Test 2: n=2, sample variance = (10-10)^2 + (10-10)^2 / 1 = 0
        # Should return 0.0 z-score
        z2, is_est2 = process_and_get_zscore(db, user_id, biomarker, 10.0)
        assert is_est2 is True
        assert z2 == 0.0
        
        # Test 3: New value is 13.0
        # Mean was 10.0, new mean = (10+10+13)/3 = 11.0
        # values: 10, 10, 13
        # mean: 11
        # m2 = (10-11)^2 + (10-11)^2 + (13-11)^2 = 1 + 1 + 4 = 6
        # sample var = 6 / 2 = 3.0
        # stddev = sqrt(3) ~ 1.732
        # z-score = (13 - 11) / 1.732 ~ 1.1547
        z3, is_est3 = process_and_get_zscore(db, user_id, biomarker, 13.0)
        assert is_est3 is True
        assert abs(z3 - 1.1547) < 0.01

def test_different_biomarkers():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    
    with Session(engine) as db:
        process_and_get_zscore(db, 1, "distress", 5.0)
        process_and_get_zscore(db, 1, "stress", 10.0)
        
        # Check DB states
        stats = db.exec(select(UserBaselineStats)).all()
        assert len(stats) == 2
        
def test_different_users():
    engine = create_engine("sqlite:///:memory:")
    SQLModel.metadata.create_all(engine)
    
    with Session(engine) as db:
        process_and_get_zscore(db, 1, "distress", 5.0)
        process_and_get_zscore(db, 2, "distress", 10.0)
        
        # Check DB states
        stats = db.exec(select(UserBaselineStats)).all()
        assert len(stats) == 2
