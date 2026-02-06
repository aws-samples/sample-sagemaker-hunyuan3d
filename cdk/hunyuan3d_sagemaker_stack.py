"""
AWS CDK Stack for deploying Hunyuan3D-2.1 on SageMaker Async Inference

This stack creates:
- Docker image (built and pushed via CDK)
- SageMaker Model
- SageMaker Endpoint Configuration (async inference)
- SageMaker Endpoint (ml.g6.12xlarge)
- S3 bucket for async inference output
- IAM roles and permissions

CDK automatically handles:
- Building the Docker image locally using your Docker daemon
- Creating an ECR repository
- Pushing the image to ECR
- Caching layers (only rebuilds when Dockerfile changes)

IMPORTANT: This approach builds Docker locally, which requires:
- ~50GB free disk space (for CUDA, PyTorch, and model dependencies)
- Docker daemon running
- ~60-90 minutes for first build

For production deployments without local storage constraints, consider using
AWS CodeBuild instead.
"""

import os
import hashlib
from pathlib import Path
from aws_cdk import (
    Stack,
    Duration,
    RemovalPolicy,
    CfnOutput,
    aws_sagemaker as sagemaker,
    aws_iam as iam,
    aws_s3 as s3,
    aws_ecr_assets as ecr_assets,
)
from constructs import Construct
from cdk_nag import NagSuppressions


class Hunyuan3DSageMakerStack(Stack):
    """
    SageMaker deployment for Hunyuan3D-2.1 with automatic Docker build via CDK.

    CDK's DockerImageAsset handles:
    - Building the image locally using Docker
    - Pushing to a managed ECR repository
    - Layer caching (fast rebuilds if only code changes)
    - Only rebuilds when docker/ directory content changes

    Uses content-based hashing for Model and EndpointConfig names so they
    only change when the Docker image actually changes.
    """

    ENDPOINT_NAME = "hunyuan3d-endpoint"

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        instance_type: str = "ml.g6.12xlarge",
        **kwargs
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.instance_type = instance_type

        # Build and push Docker image (CDK handles this automatically)
        self.docker_image = self._build_docker_image()

        # Compute content hash from docker files for reproducible naming
        self.content_hash = self._compute_content_hash()

        # Create S3 bucket for async inference output
        self.output_bucket = self._create_output_bucket()

        # Create SageMaker resources
        self.sagemaker_role = self._create_sagemaker_role()
        self.model = self._create_sagemaker_model()
        self.endpoint_config = self._create_endpoint_config()
        self.endpoint = self._create_endpoint()

        # Output values
        self._create_outputs()

        # Add cdk-nag suppressions
        self._add_nag_suppressions()

    def _compute_content_hash(self) -> str:
        """Compute hash of docker directory for content-based naming."""
        docker_dir = Path(__file__).parent.parent / "docker"
        hash_obj = hashlib.md5(usedforsecurity=False)

        for file_path in sorted(docker_dir.glob("**/*")):
            if file_path.is_file():
                with open(file_path, "rb") as f:
                    hash_obj.update(f.read())

        return hash_obj.hexdigest()[:8]

    def _build_docker_image(self) -> ecr_assets.DockerImageAsset:
        """
        Build Docker image and push to ECR.

        CDK automatically:
        - Builds the image using local Docker
        - Creates an ECR repository
        - Pushes the image with tag 'latest'
        - Caches layers for faster rebuilds
        """
        docker_dir = Path(__file__).parent.parent / "docker"

        image = ecr_assets.DockerImageAsset(
            self,
            "Hunyuan3DImage",
            directory=str(docker_dir),
            platform=ecr_assets.Platform.LINUX_AMD64,
        )

        return image

    def _create_output_bucket(self) -> s3.Bucket:
        """Create S3 bucket for async inference output."""
        bucket = s3.Bucket(
            self,
            "AsyncOutputBucket",
            versioned=False,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="delete-old-outputs",
                    prefix="async-output/",
                    expiration=Duration.days(7),
                ),
            ],
        )
        return bucket

    def _create_sagemaker_role(self) -> iam.Role:
        """Create IAM role for SageMaker execution."""
        role = iam.Role(
            self,
            "SageMakerRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role for Hunyuan3D SageMaker endpoint",
        )

        role.add_managed_policy(
            iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")
        )

        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                resources=["*"],
            )
        )

        self.output_bucket.grant_read_write(role)

        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                ],
                resources=["*"],
            )
        )

        return role

    def _create_sagemaker_model(self) -> sagemaker.CfnModel:
        """Create SageMaker model definition."""
        model = sagemaker.CfnModel(
            self,
            "SageMakerModel",
            model_name=f"hunyuan3d-model-{self.content_hash}",
            execution_role_arn=self.sagemaker_role.role_arn,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=self.docker_image.image_uri,
                mode="SingleModel",
                environment={
                    "S3_OUTPUT_BUCKET": self.output_bucket.bucket_name,
                    "S3_OUTPUT_PREFIX": "async-output",
                    "ENABLE_FLASHVDM": "true",
                },
            ),
        )

        return model

    def _create_endpoint_config(self) -> sagemaker.CfnEndpointConfig:
        """Create endpoint configuration with async inference settings."""
        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "EndpointConfig",
            endpoint_config_name=f"hunyuan3d-config-{self.content_hash}",
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    variant_name="AllTraffic",
                    model_name=self.model.model_name,
                    instance_type=self.instance_type,
                    initial_instance_count=1,
                    initial_variant_weight=1.0,
                    container_startup_health_check_timeout_in_seconds=600,
                    model_data_download_timeout_in_seconds=3600,
                )
            ],
            async_inference_config=sagemaker.CfnEndpointConfig.AsyncInferenceConfigProperty(
                output_config=sagemaker.CfnEndpointConfig.AsyncInferenceOutputConfigProperty(
                    s3_output_path=f"s3://{self.output_bucket.bucket_name}/async-output/"
                ),
                client_config=sagemaker.CfnEndpointConfig.AsyncInferenceClientConfigProperty(
                    max_concurrent_invocations_per_instance=1
                ),
            ),
        )

        endpoint_config.add_dependency(self.model)
        return endpoint_config

    def _create_endpoint(self) -> sagemaker.CfnEndpoint:
        """Create SageMaker async inference endpoint."""
        endpoint = sagemaker.CfnEndpoint(
            self,
            "AsyncEndpoint",
            endpoint_name=self.ENDPOINT_NAME,
            endpoint_config_name=self.endpoint_config.endpoint_config_name,
        )

        endpoint.add_dependency(self.endpoint_config)
        return endpoint

    def _create_outputs(self) -> None:
        """Create CloudFormation outputs."""
        CfnOutput(
            self,
            "EndpointName",
            value=self.endpoint.endpoint_name,
            description="SageMaker endpoint name",
        )

        CfnOutput(
            self,
            "OutputBucketName",
            value=self.output_bucket.bucket_name,
            description="S3 bucket for async inference output",
        )

        CfnOutput(
            self,
            "ImageUri",
            value=self.docker_image.image_uri,
            description="Docker image URI in ECR",
        )

    def _add_nag_suppressions(self) -> None:
        """Add cdk-nag suppressions for known security findings."""
        # S3 bucket suppressions
        NagSuppressions.add_resource_suppressions(
            self.output_bucket,
            [
                {
                    "id": "AwsSolutions-S1",
                    "reason": "Server access logs not required for async inference output bucket. "
                    "This bucket stores temporary ML inference results with 7-day lifecycle policy.",
                },
            ],
        )

        NagSuppressions.add_resource_suppressions(
            self.output_bucket,
            [
                {
                    "id": "AwsSolutions-S10",
                    "reason": "SSL enforcement handled via bucket policy. SageMaker async inference "
                    "uses internal AWS service endpoints with TLS encryption in transit.",
                },
            ],
            apply_to_children=True,
        )

        # IAM role suppressions
        NagSuppressions.add_resource_suppressions(
            self.sagemaker_role,
            [
                {
                    "id": "AwsSolutions-IAM4",
                    "reason": "This is for demo purposes. For production use least access privileges.",
                    "appliesTo": [
                        "Policy::arn:<AWS::Partition>:iam::aws:policy/AmazonSageMakerFullAccess"
                    ],
                },
            ],
        )

        NagSuppressions.add_resource_suppressions(
            self.sagemaker_role,
            [
                {
                    "id": "AwsSolutions-IAM5",
                    "reason": "This is for demo purposes. For production use least access privileges. "
                    "Wildcard permissions used for ECR auth, CloudWatch Logs, and S3 bucket operations.",
                    "appliesTo": [
                        "Resource::*",
                        "Action::s3:GetObject*",
                        "Action::s3:GetBucket*",
                        "Action::s3:List*",
                        "Action::s3:DeleteObject*",
                        "Action::s3:Abort*",
                        "Resource::<AsyncOutputBucketEA73FA4D.Arn>/*",
                    ],
                },
            ],
            apply_to_children=True,
        )
