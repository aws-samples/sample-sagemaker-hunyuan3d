# Hunyuan3D-2.1 on Amazon SageMaker

> **Important:** This content is designed for Proof of Concept (PoC) demonstration purposes and does not incorporate production-grade security measures. Before adopting this architecture in production, consult your company's security policies and requirements. Each production environment demands a tailored security architecture addressing its specific risks and regulatory standards. We recommend reaching out to your AWS account team for detailed guidance on secure and compliant deployment.

Deploy Tencent's Hunyuan3D-2.1 image-to-mesh model on Amazon SageMaker as an async inference endpoint.

![Architecture](./architecture.png)

## Inference Flow

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant Runtime as SageMaker Runtime
    participant S3
    participant Endpoint as SageMaker Endpoint
    participant Model as Hunyuan3D Model

    Client->>Client: Load image, encode base64
    Client->>S3: Upload request JSON
    S3-->>Client: Input location (s3://...)
    
    Client->>Runtime: invoke_endpoint_async()
    Runtime-->>Client: Output location (s3://...)
    
    Runtime->>Endpoint: Forward request
    Endpoint->>S3: Fetch input JSON
    S3-->>Endpoint: Request payload
    
    rect rgb(240, 255, 240)
        Note over Endpoint,Model: 3D Generation (~7-11s)
        Endpoint->>Model: Generate mesh from image
        Model-->>Endpoint: Raw mesh
    end
    
    Endpoint->>Endpoint: Post-process & export
    Endpoint->>S3: Upload STL/GLB + result JSON
    
    loop Poll for completion
        Client->>S3: Check output location
    end
    
    Client->>S3: Download model file
    Client->>Client: Save to local disk
```

**Read the full blog post**: [Running Image-to-Mesh Models on Amazon SageMaker](./running-image-to-mesh-models-on-sagemaker.md)

## What's Included

- **Docker Container** (`docker/`): SageMaker-compatible container with Hunyuan3D-2.1
- **Serving Script** (`docker/serve.py`): FastAPI endpoint implementing `/ping` and `/invocations`
- **CDK Stack** (`cdk/`): Infrastructure as Code for deployment
- **Client Example** (`client_example.py`): Python API for generating 3D models

## Output Formats

- **STL** (default): For 3D printing - geometry only, no textures
- **GLB**: For visualization/games - can include materials

## Prerequisites

- AWS account with SageMaker, ECR, and S3 permissions
- AWS CLI configured (`aws configure`)
- Python 3.11+
- Node.js 14+ (for AWS CDK)
- AWS CDK CLI: `npm install -g aws-cdk`
- Docker daemon running
- **~50GB free disk space** (for Docker build)
- HuggingFace token for model weights

## Deployment

```bash
cd cdk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cdk bootstrap  # First time only
cdk deploy
```

First deployment takes 2-3 hours (CUDA compilation). Subsequent deploys reuse cached layers.

## Usage

### Python API

```python
from client_example import generate_stl, generate_glb

# Generate STL for 3D printing
stl_file = generate_stl("my_image.png")

# Generate GLB for visualization
glb_file = generate_glb("my_image.png")

# With options
stl_file = generate_stl(
    "my_image.png",
    output_name="custom_name",
    seed=42,
    face_count=10000
)
```

### Command Line

```bash
# Generate STL (default)
python client_example.py my_image.png

# Generate GLB
python client_example.py my_image.png --format glb

# Custom options
python client_example.py my_image.png --output my_model --faces 20000
```

## API Reference

### Request

```json
{
    "image": "base64...",
    "filename_base": "my_model",
    "seed": 42,
    "face_count": 10000,
    "format": "stl"
}
```

### Response

```json
{
    "success": true,
    "faces": 9856,
    "vertices": 4928,
    "stl_s3_path": "s3://bucket/outputs/my_model.stl"
}
```

## Performance

On ml.g6.12xlarge with FlashVDM:

| Stage | Time |
|-------|------|
| Shape Generation | 5-8s |
| Mesh Processing | 2-3s |
| **Total** | **7-11s** |

## Project Structure

```
/
├── docker/
│   ├── Dockerfile          # SageMaker container
│   ├── serve.py            # FastAPI serving script
│   ├── model_worker.py     # Custom worker (skips texturing)
│   ├── api_models.py       # Pydantic models
│   └── requirements.txt    # Python dependencies
├── cdk/
│   ├── app.py
│   ├── hunyuan3d_sagemaker_stack.py
│   └── requirements.txt
├── client_example.py       # Python API example
└── README.md
```

## Cleanup

To avoid ongoing costs, tear down the resources when done:

```bash
cd cdk
cdk destroy
```

This removes the SageMaker endpoint, ECR repository, S3 bucket, and IAM roles.

If stack deletion fails, manually delete resources in this order:
1. SageMaker endpoint → endpoint config → model
2. ECR repository (delete images first)
3. S3 bucket (empty first)
4. CloudFormation stack

### Disclaimer
For any considerations of adopting this architecture in a production setting, it is imperative to consult with your company specific security policies and requirements. Each production environment demands a uniquely tailored security architecture that comprehensively addresses its particular risks and regulatory standards. Some links for security best practices are shared below but we strongly recommend reaching out to your account team for detailed guidance and to discuss the appropriate security architecture needed for a secure and compliant deployment.

## References

- [Hunyuan3D-2.1 GitHub](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
- [SageMaker Async Inference](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html)
- [CDK best practices](https://docs.aws.amazon.com/cdk/v2/guide/best-practices.html)

## Acknowledgments

Hunyuan3D-2.1 is developed by Tencent's Hunyuan3D Team. Credit to Tencent AI Lab for open-sourcing a production-quality model. See the [Hunyuan3D-2.1 license](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) for usage terms.

## License

Implementation code in this repository is MIT-0 licensed. See the [LICENSE](./LICENSE) file.  
Tencent Hunyuan 3D 2.1 is used under the Community License Agreement. Please see the [LICENSE](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/blob/main/LICENSE) file for the full terms.