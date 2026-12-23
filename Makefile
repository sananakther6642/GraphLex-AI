.PHONY: up down test lint eval build reindex acr-push k8s-apply scale-zero azure-up gpu-pool-add cost

up:
	docker compose up -d --build

down:
	docker compose down

test:
	poetry run pytest -v

eval:
	poetry run python -m evals.run_eval --ingest data/

lint:
	poetry run ruff check src tests scripts evals lora

build:
	docker build -t graphlex-agent -f Dockerfile .
	docker build -t graphlex-ui -f Dockerfile.ui .
	docker build -t graphlex-mcp -f Dockerfile.mcp .

reindex:
	poetry run python scripts/reindex.py data/

# --- Azure (draft: k8s/ manifests do not exist yet;  requires az CLI login and $$ACR_NAME / $$RG / $$AKS_NAME set) ---

acr-push:
	az acr build --registry $$ACR_NAME --image graphlex-agent:$$(git rev-parse --short HEAD) -f Dockerfile .
	az acr build --registry $$ACR_NAME --image graphlex-ui:$$(git rev-parse --short HEAD) -f Dockerfile.ui .
	az acr build --registry $$ACR_NAME --image graphlex-mcp:$$(git rev-parse --short HEAD) -f Dockerfile.mcp .

k8s-apply:
	kubectl apply -k k8s/overlays/cpu

scale-zero:
	kubectl scale deploy vllm-chat vllm-embed graphlex-agent graphlex-ui graphlex-mcp --replicas=0 -n graphlex
	az aks nodepool scale -g $$RG --cluster-name $$AKS_NAME -n userpool --node-count 0
	kubectl delete svc graphlex-ui -n graphlex --ignore-not-found

azure-up:
	az group create --name $$RG --location westeurope
	az acr create --resource-group $$RG --name $$ACR_NAME --sku Basic
	az aks create --resource-group $$RG --name $$AKS_NAME \
		--node-count 1 --nodepool-name systempool --node-vm-size Standard_B2s \
		--enable-cluster-autoscaler --attach-acr $$ACR_NAME

gpu-pool-add:
	az aks nodepool add --resource-group $$RG --cluster-name $$AKS_NAME \
		--name gpupool --node-vm-size Standard_NC4as_T4_v3 --priority Spot \
		--eviction-policy Delete --node-count 1 --min-count 0 --max-count 1 \
		--enable-cluster-autoscaler

cost:
	az consumption usage list --output table
