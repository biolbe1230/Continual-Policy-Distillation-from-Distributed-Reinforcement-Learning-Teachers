#!/usr/bin/env bash

cw_v1_prepare_osmesa() {
  export CW_OSMESA_ROOT="/tmp/cw-osmesa-root"
  local deb_dir="/tmp/cw-osmesa-debs"
  local osmesa_header="${CW_OSMESA_ROOT}/usr/include/GL/osmesa.h"

  if [[ ! -f "${osmesa_header}" ]]; then
    mkdir -p "${CW_OSMESA_ROOT}" "${deb_dir}"

    if ! compgen -G "${deb_dir}/*.deb" >/dev/null; then
      (
        cd "${deb_dir}"
        apt-get download libosmesa6-dev mesa-common-dev libgl1-mesa-dev libosmesa6
      )
    fi

    local deb
    for deb in "${deb_dir}"/*.deb; do
      dpkg-deb -x "${deb}" "${CW_OSMESA_ROOT}"
    done
  fi

  if [[ ! -f "${osmesa_header}" ]]; then
    echo "[CW-v1] Missing GL/osmesa.h after preparing ${CW_OSMESA_ROOT}" >&2
    echo "[CW-v1] Install system packages: sudo apt-get install -y libosmesa6-dev mesa-common-dev libgl1-mesa-dev" >&2
    return 2
  fi

  export CPATH="${CW_OSMESA_ROOT}/usr/include"
  export LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu"
  export LD_LIBRARY_PATH="${CW_OSMESA_ROOT}/usr/lib/x86_64-linux-gnu"
}
