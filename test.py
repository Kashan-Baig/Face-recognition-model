from sqlalchemy import text
from db import SessionLocal

with SessionLocal() as db:
    try:
        db.execute(text("INSERT INTO employees (name) VALUES (:name)"), {"name": "TestEmployee"})
        db.commit()
        print("Inserted TestEmployee successfully!")
    except Exception as e:
        db.rollback()
        print("Insert failed:", e)
