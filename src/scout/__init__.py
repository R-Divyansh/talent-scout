# Load .env once, when the package is first imported,
# so every module can read os.getenv(...) safely.
from dotenv import load_dotenv

load_dotenv()