import sys
import os
import aws_cdk as cdk

# Ensure current directory is on the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import cdk_stack from inside the cdk package directory
from cdk.cdk_stack import MlPipelineStack

app = cdk.App()

# Deploy to the environment the CDK CLI resolves from your AWS credentials.
# (A previously hardcoded account="000000000000" was a LocalStack placeholder
# and would make `cdk deploy` target a non-existent real account.)
MlPipelineStack(
    app,
    "MlPipelineStack",
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get("CDK_DEFAULT_REGION", "us-east-1"),
    )
)

app.synth()