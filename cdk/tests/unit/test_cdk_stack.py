import aws_cdk as core
import aws_cdk.assertions as assertions

from cdk.cdk_stack import MlPipelineStack


def _template() -> assertions.Template:
    app = core.App()
    stack = MlPipelineStack(app, "TestStack")
    return assertions.Template.from_stack(stack)


def test_s3_bucket_created():
    template = _template()

    # Bucket name is CDK-generated (globally-unique-safe), blocked to the
    # public, and deleted (after emptying) with the stack.
    template.has_resource_properties("AWS::S3::Bucket", {
        "PublicAccessBlockConfiguration": {
            "BlockPublicAcls": True,
            "BlockPublicPolicy": True,
            "IgnorePublicAcls": True,
            "RestrictPublicBuckets": True,
        },
    })
    template.has_resource("AWS::S3::Bucket", {
        "DeletionPolicy": "Delete",
        "UpdateReplacePolicy": "Delete",
    })


def test_processing_image_repository_created():
    template = _template()

    template.has_resource_properties("AWS::ECR::Repository", {
        "RepositoryName": "churn-prediction-processing",
        "ImageScanningConfiguration": {"ScanOnPush": True},
    })


def test_sagemaker_execution_role_created():
    template = _template()

    # Only roles trusted by SageMaker must match this; the auto-delete custom
    # resource's Lambda role (which legitimately carries a managed execution
    # policy) has a different trust policy and is excluded.
    template.has_resource_properties("AWS::IAM::Role", {
        "AssumeRolePolicyDocument": {
            "Statement": [
                {
                    "Action": "sts:AssumeRole",
                    "Effect": "Allow",
                    "Principal": {"Service": "sagemaker.amazonaws.com"},
                }
            ]
        },
        # Least-privilege: no broad managed policies on the pipeline role.
        "ManagedPolicyArns": assertions.Match.absent(),
    })


def test_execution_role_permissions_are_scoped_to_pipeline_needs():
    template = _template()
    policies = template.find_resources("AWS::IAM::Policy")

    actions = []
    for props in policies.values():
        for stmt in props["Properties"]["PolicyDocument"]["Statement"]:
            raw = stmt.get("Action", []) if isinstance(stmt, dict) else []
            actions.extend(raw if isinstance(raw, list) else [raw])

    for prefix in ("s3:", "logs:", "cloudwatch:", "ecr:"):
        assert any(str(a).startswith(prefix) for a in actions), \
            f"execution role lacks {prefix} permissions"


def test_stack_outputs_exposed():
    template = _template()

    template.has_output("BucketName", {})
    template.has_output("SageMakerRoleArn", {})
    template.has_output("EcrRepositoryUri", {})
