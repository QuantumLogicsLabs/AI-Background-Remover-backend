import logging
import os
from fastapi import APIRouter, Depends, HTTPException
from typing import Dict, Any

from models.user import UserOut
from services.auth import get_current_user
from services.database import get_collection

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Auth"])

OUTPUT_DIR = "output"

@router.get("/stats")
async def get_user_stats(current_user: UserOut = Depends(get_current_user)) -> Dict[str, Any]:
    """
    Return aggregated usage statistics for the dashboard:
    - Operation counts (remove_bg, enhance, replace_bg, smart_crop, recolor)
    - Storage used (in bytes)
    """
    uid = current_user.user_id

    # History Counts & Storage
    sources = [
        ("history",            "remove_bg",   "output_filename"),
        ("enhance_history",    "enhance",     "output_filename"),
        ("replace_bg_history", "replace_bg",  "output_filename"),
        ("smart_crop_history", "smart_crop",  "output_filename"),
        ("recolor_history",    "recolor",     "output_filename"),
    ]

    operations = {
        "remove_bg": 0,
        "enhance": 0,
        "replace_bg": 0,
        "smart_crop": 0,
        "recolor": 0,
    }

    total_images = 0
    storage_bytes = 0

    for col_name, op_type, filename_field in sources:
        try:
            collection = get_collection(col_name)
            # Find all docs for this user
            cursor = collection.find({"user_id": uid}, {"_id": 0, filename_field: 1})
            docs = await cursor.to_list(length=None)

            count = len(docs)
            operations[op_type] = count
            total_images += count

            # Calculate storage
            for doc in docs:
                filename = doc.get(filename_field)
                if filename:
                    # Resolve path
                    safe_filename = os.path.basename(filename)
                    file_path = os.path.join(OUTPUT_DIR, safe_filename)
                    if os.path.exists(file_path):
                        storage_bytes += os.path.getsize(file_path)

        except Exception:
            # Keep the dashboard working if one collection fails,
            # but leave a trace so the problem can be found.
            logger.warning("Could not read stats from collection '%s'", col_name, exc_info=True)

    return {
        "operations": operations,
        "total_images": total_images,
        "storage_bytes": storage_bytes
    }