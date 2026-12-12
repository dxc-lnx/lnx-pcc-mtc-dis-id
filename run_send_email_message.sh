#!/bin/bash
#!/bin/bash

# find the PID of make train
# >ps -u dxcheng
PID=$(pgrep -u "dxcheng" -f "make" | head -n 1)

if [ -z "$PID" ]; then
    echo "Process not found"
    exit 1
fi

echo "Monitoring PID $PID..."

while kill -0 "$PID" 2>/dev/null; do
    sleep 60
done

MESSAGE="The training PCC on S61"

curl -f -X POST https://ecc-ce.csuchico.edu/PotholeRMS/public/api/nl-email \
  -H "Content-Type: application/json" \
  -d "$(jq -n \
        --arg to "dxcheng@csuchico.edu" \
        --arg subject "$MESSAGE" \
        --arg body "$MESSAGE completed successfully" \
        '{to: $to, subject: $subject, body: $body}')"
