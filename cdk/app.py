#!/usr/bin/env python3
"""
CDK Application for Hunyuan3D SageMaker Deployment

Usage:
    cdk deploy

The Docker image is built and pushed automatically as part of deployment.
"""

import os
from aws_cdk import App, Environment, Aspects
from hunyuan3d_sagemaker_stack import Hunyuan3DSageMakerStack
from cdk_nag import AwsSolutionsChecks

app = App()

# Optional: Customize instance type (default: ml.g6.12xlarge)
instance_type = os.environ.get("INSTANCE_TYPE", "ml.g6.12xlarge")

# Create stack
Hunyuan3DSageMakerStack(
    app,
    "Hunyuan3DSageMakerStack",
    instance_type=instance_type,
    env=Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
    ),
)

Aspects.of(app).add(AwsSolutionsChecks(verbose=True))
app.synth()
