Screenshots used by submission.tex, in document order. Rebuild with the command at the top of submission.tex.
A missing file shows as a dashed placeholder box.

01-task-role-permissions.png           IAM console: the task role's Permissions tab, both inline policies expanded.
01b-execution-role-permissions.png     IAM console: the execution role's single inline policy (full policy is in the listing below).
01c-lambda-role-permissions.png        IAM console: the guardrail Lambda role's single inline policy.
02a-build-terminal.png                 Terminal: logging in to ECR and building the ARM64 image from commit \texttt{bf26b5f}.
02c-push-terminal.png                  Terminal: \texttt{docker push}; ECR returns digest \texttt{sha256:b251ef88...df29e442}.
03a-register-terminal.png              Terminal: registering task definition revision 6.
03b-run-task-terminal.png              Terminal: \texttt{run-task} starts task \texttt{071340d0...} on revision 6 in the private subnet
(\texttt{assignPublicIp=DISABLED}).
03c-describe-task-terminal.png         Terminal: \texttt{describe-tasks} after the task stopped: subnet
\texttt{subnet-0af82a20953b85ba7}, private IP 10.0.134.220, container exit code 0.
03d-describe-task-terminal-end.png     Terminal: end of the same output: \texttt{EssentialContainerExited}, revision 6.
03e-task-role-terminal.png             Terminal: task definition revision 6 runs under the dedicated task role and execution role.
04a-ecs-tasks-list.png                 ECS console: the cluster's one task, stopped.
04b-ecs-task-stopped.png               ECS console: task \texttt{071340d0...} on revision 6, ``Essential container in task exited''.
The red ``Running'' marker is how the console shows any task that has stopped; the exit code is in the next figure.
04c-ecs-container-exit-code.png        ECS console: container \texttt{recommendation-agent} exited with code 0, running the
pushed image digest.
04d-ecs-network-bindings.png           ECS console: no network bindings. The container opens no port.
05a-cloudwatch-log-stream.png          CloudWatch Logs: stream \texttt{ecs/recommendation-agent/071340d0...}, one
\texttt{attempt} and one \texttt{result} line per case, every case decided on attempt 1.
06-dynamodb-items.png                  DynamoDB: the decisions table after the run. Six items, each with the run ID from its log
06b-dynamodb-app002-item.png           DynamoDB: the APP-002 item opened in the console (DynamoDB JSON).
line and no guardrail findings; APP-002 is \texttt{refer}, run \texttt{6697c699...}.
07a-security-group-inbound.png         Security group \texttt{sg-03d81bce8091451b0}: 0 inbound rules, 1 outbound rule; the
Inbound rules tab is empty.
07b-security-group-outbound.png        The one outbound rule: HTTPS, TCP 443, to 0.0.0.0/0.
08a-vpc-details.png                    VPC \texttt{vpc-0822e5d1b4eee03c6}: 10.0.0.0/16, DNS resolution and hostnames enabled, not the
default VPC.
08-subnet-routes.png                   VPC resource map: the two subnets; the four route tables (public, private, the regional NAT's own
\texttt{rtb-08038d26...}, and the unused main table); the internet gateway and the NAT gateway.
09a-onprem-ollama-terminal.png         Terminal: the local model in \texttt{ollama list}, and loaded on the GPU in
\texttt{ollama ps}.
09b-onprem-result-terminal.png         Terminal: the saved result of the on-prem APP-002 run \texttt{ec80069c...}:
\texttt{refer}, score 55, no guardrail findings.
