from aws_cdk import (
    CfnOutput,
    RemovalPolicy,
    Stack,
    aws_ecr as ecr,
    aws_iam as iam,
    aws_s3 as s3,
)
from constructs import Construct


class MlPipelineStack(Stack):
    """Infrastructure for the churn-prediction pipeline on SageMaker.

    Resources:
      * S3 bucket          -- data lake: raw events, features, model artifacts.
      * ECR repository     -- hosts the Processing job's Docker image (docker/).
      * IAM execution role -- assumed by the SageMaker Processing job; scoped
                              to the bucket, SageMaker log groups and the repo.

    The stack exposes its coordinates as CloudFormation outputs
    (BucketName, SageMakerRoleArn, EcrRepositoryUri) which
    ``src/run_sagemaker_job.py`` consumes to launch the actual pipeline.
    """

    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # 1. S3 bucket for data and model artifacts.
        #    No hardcoded name: S3 bucket names are globally unique across all
        #    AWS accounts, so a fixed name risks a collision on creation. CDK
        #    generates a unique one instead; the launcher passes the resolved
        #    name to the pipeline via the ML_BUCKET environment variable
        #    (every pipeline stage already honours ML_BUCKET).
        self.bucket = s3.Bucket(
            self, "MlDataBucket",
            removal_policy=RemovalPolicy.DESTROY,
            # Empty the bucket on stack deletion; otherwise `cdk destroy`
            # fails with BucketNotEmpty once the pipeline has written objects.
            auto_delete_objects=True,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
        )

        # 2. ECR repository hosting the Processing-job image. Names are
        #    per-account/per-region, unlike S3, so a fixed name is safe here.
        self.ecr_repo = ecr.Repository(
            self, "ProcessingImageRepo",
            repository_name="churn-prediction-processing",
            image_scan_on_push=True,
            removal_policy=RemovalPolicy.DESTROY,
        )

        # 3. Execution role for the SageMaker Processing job. Least-privilege:
        #    read/write on the pipeline bucket, CloudWatch Logs under
        #    /aws/sagemaker/, custom-metric publication and pull access to the
        #    private processing image -- instead of AmazonS3FullAccess /
        #    CloudWatchLogsFullAccess managed policies.
        self.sagemaker_role = iam.Role(
            self, "SageMakerExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role for the churn-prediction SageMaker Processing job",
        )
        self.bucket.grant_read_write(self.sagemaker_role)

        self.sagemaker_role.add_to_policy(iam.PolicyStatement(
            sid="WriteProcessingJobLogs",
            actions=[
                "logs:CreateLogGroup",
                "logs:CreateLogStream",
                "logs:PutLogEvents",
                "logs:DescribeLogStreams",
            ],
            resources=[self.format_arn(
                service="logs",
                resource="log-group",
                resource_name="/aws/sagemaker/*",
            )],
        ))
        self.sagemaker_role.add_to_policy(iam.PolicyStatement(
            sid="PublishProcessingMetrics",
            actions=["cloudwatch:PutMetricData"],
            resources=["*"],
        ))

        # Pull access for the private image (grants ecr:GetAuthorizationToken
        # plus the repo-scoped layer/image reads).
        self.ecr_repo.grant_pull(self.sagemaker_role)

        # 4. Outputs consumed by scripts/build_and_push.sh and
        #    src/run_sagemaker_job.py.
        CfnOutput(self, "BucketName", value=self.bucket.bucket_name,
                  description="Data-lake bucket for events/features/models")
        CfnOutput(self, "SageMakerRoleArn", value=self.sagemaker_role.role_arn,
                  description="Execution role ARN for the Processing job")
        CfnOutput(self, "EcrRepositoryUri", value=self.ecr_repo.repository_uri,
                  description="URI of the Processing image repository")