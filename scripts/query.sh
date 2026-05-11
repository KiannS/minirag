#!/bin/bash
# Usage: ./scripts/query.sh "your question here" [strategy]

QUESTION=$1
STRATEGY=${2:-}

if [ -z "$QUESTION" ]; then
    echo "Usage: $0 \"your question\" [strategy]"
    exit 1
fi

if [ -n "$STRATEGY" ]; then
    BODY="{\"question\": \"$QUESTION\", \"chunk_strategy\": \"$STRATEGY\"}"
else
    BODY="{\"question\": \"$QUESTION\"}"
fi

curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "$BODY" \
  | python3 -m json.tool
