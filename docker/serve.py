#!/usr/bin/env python
"""
SageMaker serving wrapper for Hunyuan3D-2.1

Endpoints:
- /ping: Health check (returns 200 when ready)
- /invocations: Inference (image → 3D model)

Output formats:
- STL (default): For 3D printing
- GLB: For visualization/games (set format="glb" in request)
"""

import os
import sys
import asyncio
import uuid
import base64
import io
import traceback

sys.path.insert(0, '/workspace/Hunyuan3D-2.1')
sys.path.insert(0, '/workspace/Hunyuan3D-2.1/hy3dshape')
sys.path.insert(0, '/workspace/Hunyuan3D-2.1/hy3dpaint')

import boto3
import torch
import trimesh
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from api_models import GenerationRequest
from logger_utils import build_logger
from constants import DEFAULT_SAVE_DIR
from model_worker import ModelWorker
from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover, FaceReducer

# Configuration
SAVE_DIR = os.environ.get('SAGEMAKER_MODEL_DIR', DEFAULT_SAVE_DIR)
worker_id = str(uuid.uuid4())[:6]
logger = build_logger("sagemaker_server", f"{SAVE_DIR}/sagemaker_server.log")

# Global state
worker = None
model_semaphore = None
floater_remover = None
degenerate_remover = None
face_reducer = None
model_initialized = False

app = FastAPI(title="Hunyuan3D-2.1 SageMaker Endpoint", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


# =============================================================================
# Mesh Processing
# =============================================================================

def process_mesh(mesh: trimesh.Trimesh, max_faces: int = 40000) -> trimesh.Trimesh:
    """Remove floaters, degenerate faces, and reduce face count."""
    mesh = floater_remover(mesh)
    mesh = degenerate_remover(mesh)
    if mesh.faces.shape[0] > max_faces:
        mesh = face_reducer(mesh, max_facenum=max_faces)
    return mesh


def export_mesh(mesh: trimesh.Trimesh, filename_base: str, output_format: str) -> str:
    """
    Export mesh to specified format.
    
    Args:
        mesh: Processed trimesh object
        filename_base: Base name for output file
        output_format: 'stl' or 'glb'
    
    Returns:
        Local path to exported file
    """
    filename = f"{filename_base}.{output_format}"
    local_path = f"/tmp/{filename}"
    mesh.export(local_path)
    logger.info(f"Exported {output_format.upper()}: {local_path}")
    return local_path


# =============================================================================
# S3 Upload
# =============================================================================

def upload_to_s3(local_path: str, filename: str, metadata: dict = None) -> str:
    """
    Upload file to S3.
    
    Args:
        local_path: Path to local file
        filename: Target filename in S3
        metadata: Optional S3 object metadata
    
    Returns:
        S3 URI (s3://bucket/key)
    
    Raises:
        HTTPException if S3_OUTPUT_BUCKET not configured
    """
    s3_bucket = os.environ.get('S3_OUTPUT_BUCKET')
    s3_prefix = os.environ.get('S3_OUTPUT_PREFIX', 'outputs')
    
    if not s3_bucket:
        raise HTTPException(status_code=500, detail="S3_OUTPUT_BUCKET not configured")
    
    s3_client = boto3.client('s3')
    s3_key = f"{s3_prefix}/{filename}"
    
    extra_args = {'Metadata': metadata} if metadata else {}
    s3_client.upload_file(local_path, s3_bucket, s3_key, ExtraArgs=extra_args if extra_args else None)
    
    s3_path = f"s3://{s3_bucket}/{s3_key}"
    logger.info(f"Uploaded to S3: {s3_path}")
    return s3_path


# =============================================================================
# Model Initialization
# =============================================================================

def initialize_model():
    """Initialize model and mesh processors."""
    global worker, model_semaphore, floater_remover, degenerate_remover, face_reducer, model_initialized
    
    try:
        logger.info("Initializing Hunyuan3D-2.1...")
        os.makedirs(SAVE_DIR, exist_ok=True)
        
        # Initialize mesh processors
        floater_remover = FloaterRemover()
        degenerate_remover = DegenerateFaceRemover()
        face_reducer = FaceReducer()
        model_semaphore = asyncio.Semaphore(5)
        
        # Model configuration from environment
        model_path = os.environ.get('MODEL_PATH', 'tencent/Hunyuan3D-2.1')
        subfolder = os.environ.get('MODEL_SUBFOLDER', 'hunyuan3d-dit-v2-1')
        device = os.environ.get('DEVICE', 'cuda')
        enable_flashvdm = os.environ.get('ENABLE_FLASHVDM', 'true').lower() == 'true'
        low_vram_mode = os.environ.get('LOW_VRAM_MODE', 'false').lower() == 'true'
        mc_algo = os.environ.get('MC_ALGO', 'mc')
        
        logger.info(f"Config: model={model_path}, flashvdm={enable_flashvdm}")
        
        worker = ModelWorker(
            model_path=model_path,
            subfolder=subfolder,
            device=device,
            low_vram_mode=low_vram_mode,
            worker_id=worker_id,
            model_semaphore=model_semaphore,
            save_dir=SAVE_DIR,
            mc_algo=mc_algo,
            enable_flashvdm=enable_flashvdm,
            compile=False
        )
        
        model_initialized = True
        logger.info("Model initialization complete!")
        return True
        
    except Exception as e:
        logger.error(f"Failed to initialize: {e}")
        traceback.print_exc()
        model_initialized = False
        return False


# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/ping")
async def ping():
    """Health check endpoint."""
    return Response(status_code=200 if model_initialized else 503)


@app.post("/invocations")
async def invocations(request: Request):
    """
    Inference endpoint.
    
    Request body:
    {
        "image": "base64...",           # Required: base64-encoded image
        "filename_base": "my_model",    # Optional: output filename (default: uuid)
        "seed": 1234,                   # Optional: random seed
        "face_count": 10000,            # Optional: max faces (default: 10000)
        "format": "stl"                 # Optional: "stl" (default) or "glb"
    }
    
    Response:
    {
        "success": true,
        "faces": 9876,
        "vertices": 4938,
        "stl_s3_path": "s3://bucket/outputs/my_model.stl"
        // or "glb_s3_path" if format="glb"
    }
    """
    file_path = None
    local_output_path = None
    
    try:
        if not model_initialized:
            raise HTTPException(status_code=503, detail="Model not initialized")
        
        input_data = await request.json()
        if 'image' not in input_data:
            raise HTTPException(status_code=400, detail="Missing 'image' field")
        
        # Parse parameters
        image_b64 = input_data['image']
        filename_base = input_data.get('filename_base', str(uuid.uuid4())[:8])
        seed = input_data.get('seed', 1234)
        face_count = input_data.get('face_count', 10000)
        output_format = input_data.get('format', 'stl').lower()
        
        # Validate format
        if output_format not in ['stl', 'glb']:
            raise HTTPException(status_code=400, detail="format must be 'stl' or 'glb'")
        
        # Validate image
        try:
            image_bytes = base64.b64decode(image_b64)
            Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image: {e}")
        
        logger.info(f"Generating mesh: {filename_base} (format={output_format})")
        
        # Generate 3D model
        generation_request = GenerationRequest(
            image=image_b64,
            remove_background=True,
            texture=False,  # Skip texturing for faster generation
            seed=seed,
            face_count=face_count,
            type=output_format
        )
        
        file_path, _ = worker.generate(filename_base, generation_request.dict())
        logger.info(f"Generation complete: {file_path}")
        
        # Process mesh
        mesh = trimesh.load(file_path)
        processed_mesh = process_mesh(mesh, max_faces=face_count)
        logger.info(f"Processed: {processed_mesh.faces.shape[0]} faces")
        
        # Export to requested format
        output_filename = f"{filename_base}.{output_format}"
        local_output_path = export_mesh(processed_mesh, filename_base, output_format)
        
        # Upload to S3
        s3_path = upload_to_s3(local_output_path, output_filename)
        
        # Build response
        response = {
            'success': True,
            'faces': int(processed_mesh.faces.shape[0]),
            'vertices': int(processed_mesh.vertices.shape[0]),
            f'{output_format}_s3_path': s3_path
        }
        
        return JSONResponse(content=response)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup temp files
        if file_path and os.path.exists(file_path):
            os.remove(file_path)
        if local_output_path and os.path.exists(local_output_path):
            os.remove(local_output_path)


@app.get("/")
async def root():
    return {"service": "Hunyuan3D-2.1", "status": "ready" if model_initialized else "initializing"}


@app.on_event("startup")
async def startup_event():
    initialize_model()


if __name__ == '__main__':
    port = int(os.environ.get('SAGEMAKER_BIND_TO_PORT', 8080))
    uvicorn.run(app, host='0.0.0.0', port=port, log_level="info", timeout_keep_alive=300)
