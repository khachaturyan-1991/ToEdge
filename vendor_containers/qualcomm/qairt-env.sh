# Sourced by the entrypoint and interactive/login shells.
if [ -z "${QAIRT_ENV_READY:-}" ]; then
    source /opt/venv/bin/activate
    source "$(cat /etc/qairt-sdk-root)/bin/envsetup.sh"
    export QAIRT_ENV_READY=1
fi
