from src.database import init_db, SessionLocal
from src.auth import create_user, UserCreate

def initialize_database():
    print("Creating database tables...")
    init_db()
    print("✓ Tables created")
    
    db = SessionLocal()
    try:
        admin = UserCreate(
            email="admin@churnguard.ai",
            username="admin",
            password="admin123",
            full_name="Admin User",
            role="admin"
        )
        create_user(db, admin)
        print("✓ Admin user created")
        print("\nLogin credentials:")
        print("  Username: admin")
        print("  Password: admin123")
        
        demo = UserCreate(
            email="demo@churnguard.ai",
            username="demo",
            password="demo123",
            full_name="Demo User",
            role="user"
        )
        create_user(db, demo)
        print("✓ Demo user created")
        print("\nDemo credentials:")
        print("  Username: demo")
        print("  Password: demo123")
        
    except Exception as e:
        print(f"Note: {e}")
    finally:
        db.close()
    
    print("\n✅ Database initialized successfully!")

if __name__ == "__main__":
    initialize_database()