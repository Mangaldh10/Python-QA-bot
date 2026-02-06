from supabase import create_client
from app.config import SUPABASE_URL, SUPABASE_KEY

def get_supabase_client():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise ValueError("Supabase URL or key is not set")
    return create_client(SUPABASE_URL, SUPABASE_KEY)