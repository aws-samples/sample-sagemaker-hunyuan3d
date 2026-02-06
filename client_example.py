#!/usr/bin/env python3
"""
Example client for Hunyuan3D-2.1 SageMaker Async Endpoint

Usage:
    # Generate STL (default, for 3D printing)
    python client_example.py my_image.png
    
    # Generate GLB (for visualization/games)
    python client_example.py my_image.png --format glb
    
    # Custom output name
    python client_example.py my_image.png --output my_model
"""

import base64
import json
import time
import sys
import argparse
import boto3

# Configuration - update these for your deployment
ENDPOINT_NAME = "hunyuan3d-endpoint"
REGION = "us-east-1"


def get_endpoint_bucket(sagemaker_client, endpoint_name: str) -> str:
    """Get S3 bucket from endpoint configuration."""
    endpoint = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
    config = sagemaker_client.describe_endpoint_config(
        EndpointConfigName=endpoint['EndpointConfigName']
    )
    s3_output_path = config['AsyncInferenceConfig']['OutputConfig']['S3OutputPath']
    return s3_output_path.replace('s3://', '').split('/')[0]


def upload_request(s3_client, bucket: str, payload: dict, filename_base: str) -> str:
    """Upload inference request to S3."""
    input_key = f"async-input/{filename_base}.json"
    s3_client.put_object(
        Bucket=bucket,
        Key=input_key,
        Body=json.dumps(payload),
        ContentType='application/json'
    )
    return f"s3://{bucket}/{input_key}"


def invoke_endpoint(runtime_client, endpoint_name: str, input_location: str) -> str:
    """Invoke async endpoint and return output location."""
    response = runtime_client.invoke_endpoint_async(
        EndpointName=endpoint_name,
        InputLocation=input_location,
        ContentType='application/json'
    )
    return response['OutputLocation']


def wait_for_result(
    s3_client, output_location: str, timeout: int = 300, poll_interval: int = 5
) -> dict:
    """Wait for async inference result."""
    parts = output_location.replace('s3://', '').split('/', 1)
    bucket, key = parts[0], parts[1]
    
    start = time.time()
    while time.time() - start < timeout:
        try:
            s3_client.head_object(Bucket=bucket, Key=key)
            response = s3_client.get_object(Bucket=bucket, Key=key)
            return json.loads(response['Body'].read())
        except s3_client.exceptions.ClientError:
            elapsed = int(time.time() - start)
            print(f"  [{elapsed}s] Processing...")
            time.sleep(poll_interval)  # Intentional polling delay for async result
    
    raise TimeoutError(f"Generation timed out after {timeout}s")


def download_model(s3_client, s3_path: str, local_path: str):
    """Download generated model from S3."""
    parts = s3_path.replace('s3://', '').split('/', 1)
    bucket, key = parts[0], parts[1]
    s3_client.download_file(bucket, key, local_path)


def generate_3d_model(
    image_path: str,
    output_name: str = None,
    output_format: str = "stl",
    seed: int = 42,
    face_count: int = 10000,
    endpoint_name: str = ENDPOINT_NAME,
    region: str = REGION
) -> str:
    """
    Generate a 3D model from an image using SageMaker async inference.
    
    Args:
        image_path: Path to input image (PNG, JPG)
        output_name: Base name for output file (default: derived from image_path)
        output_format: "stl" (default, for 3D printing) or "glb" (for visualization)
        seed: Random seed for reproducibility
        face_count: Maximum number of faces in output mesh
        endpoint_name: SageMaker endpoint name
        region: AWS region
    
    Returns:
        Path to downloaded model file
    """
    # Initialize AWS clients
    sagemaker = boto3.client('sagemaker', region_name=region)
    runtime = boto3.client('sagemaker-runtime', region_name=region)
    s3 = boto3.client('s3', region_name=region)
    
    # Get S3 bucket from endpoint config
    bucket = get_endpoint_bucket(sagemaker, endpoint_name)
    print(f"Using bucket: {bucket}")
    
    # Prepare request
    if output_name is None:
        output_name = image_path.rsplit('.', 1)[0].rsplit('/', 1)[-1]
    
    with open(image_path, 'rb') as f:
        image_b64 = base64.b64encode(f.read()).decode()
    
    payload = {
        "image": image_b64,
        "filename_base": output_name,
        "seed": seed,
        "face_count": face_count,
        "format": output_format
    }
    
    # Upload request to S3
    input_location = upload_request(s3, bucket, payload, output_name)
    print(f"Uploaded request: {input_location}")
    
    # Invoke endpoint
    output_location = invoke_endpoint(runtime, endpoint_name, input_location)
    print(f"Request submitted. Waiting for result...")
    
    # Wait for result
    result = wait_for_result(s3, output_location)
    
    if not result.get('success'):
        raise RuntimeError(f"Generation failed: {result.get('error')}")
    
    print(f"Generation complete: {result['faces']} faces, {result['vertices']} vertices")
    
    # Download model
    s3_path_key = f"{output_format}_s3_path"
    model_s3_path = result[s3_path_key]
    local_file = f"{output_name}.{output_format}"
    download_model(s3, model_s3_path, local_file)
    print(f"Downloaded: {local_file}")
    
    return local_file


# =============================================================================
# Convenience functions for specific formats
# =============================================================================

def generate_stl(image_path: str, output_name: str = None, **kwargs) -> str:
    """
    Generate STL file for 3D printing.
    
    Example:
        stl_file = generate_stl("my_image.png")
        # Output: my_image.stl
    """
    return generate_3d_model(image_path, output_name, output_format="stl", **kwargs)


def generate_glb(image_path: str, output_name: str = None, **kwargs) -> str:
    """
    Generate GLB file for visualization/games.
    
    Example:
        glb_file = generate_glb("my_image.png")
        # Output: my_image.glb
    """
    return generate_3d_model(image_path, output_name, output_format="glb", **kwargs)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Generate 3D model from image using Hunyuan3D-2.1'
    )
    parser.add_argument('image', help='Path to input image')
    parser.add_argument('--output', '-o', help='Output filename (without extension)')
    parser.add_argument(
        '--format', '-f',
        choices=['stl', 'glb'],
        default='stl',
        help='Output format: stl (3D printing) or glb (visualization)'
    )
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--faces', type=int, default=10000, help='Max face count')
    parser.add_argument('--endpoint', default=ENDPOINT_NAME, help='Endpoint name')
    parser.add_argument('--region', default=REGION, help='AWS region')
    
    args = parser.parse_args()
    
    try:
        output_file = generate_3d_model(
            image_path=args.image,
            output_name=args.output,
            output_format=args.format,
            seed=args.seed,
            face_count=args.faces,
            endpoint_name=args.endpoint,
            region=args.region
        )
        print(f"\nSuccess! Open {output_file} in your 3D viewer or slicer.")
    except Exception as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
