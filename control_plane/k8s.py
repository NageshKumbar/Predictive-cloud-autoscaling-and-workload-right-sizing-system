"""Lazy Kubernetes client bootstrap shared by the actuator and the consolidator.

The ``kubernetes`` package is only imported when DRY_RUN=false code paths run, so the simulator
works on machines without cluster access. Configuration is resolved in-cluster first (ServiceAccount
token mounted by k8s_manifests/rbac.yaml), then from ~/.kube/config / $KUBECONFIG.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger("control_plane.k8s")

_lock = threading.Lock()
_loaded = False


def load_kube_config() -> Any:
    """Load cluster credentials once and return the ``kubernetes.client`` module."""
    global _loaded
    from kubernetes import client, config  # imported lazily on purpose

    with _lock:
        if not _loaded:
            try:
                config.load_incluster_config()
                logger.info("loaded in-cluster Kubernetes configuration")
            except config.ConfigException:
                config.load_kube_config()
                logger.info("loaded Kubernetes configuration from kubeconfig")
            _loaded = True
    return client


def parse_cpu_millicores(value: str | None) -> float:
    if not value:
        return 0.0
    from kubernetes.utils import parse_quantity

    return float(parse_quantity(value)) * 1000.0


def parse_memory_mebibytes(value: str | None) -> float:
    if not value:
        return 0.0
    from kubernetes.utils import parse_quantity

    return float(parse_quantity(value)) / (1024.0 * 1024.0)
