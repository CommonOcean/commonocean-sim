#!/usr/bin/env bash

# variables
PYTHON_VERSION=3.10
JOBS=$(($(nproc)<32 ? $(nproc) : 32))
ENV=""
VERSION="standard"

INSTALL_FOLDER="install"
INSTALL_DIR="$(pwd)/install"
#INSTALL_DIR == folder ../install

# Parse args
while [[ $# -gt 0 ]]; do
  key="$1"
  case $key in
  -h | --help)
    echo -e "${USAGE}"
    exit 1
    ;;

  -e | --env)
    ENVIRONMENT="$2"
    ENVIRONMENT=${ENVIRONMENT%/}
    shift # past argument
    shift # past value
    ;;

  --python)
    PYTHON_VERSION="$2"
    shift # past argument
    shift # past value
    ;;

  -v | --version)
    VERSION="$2"
    shift # past argument
    shift # past value
    ;;
  esac
done

# ---- start functions ----
function safe_cd() {
  print_info "cd to ${@}"
  cd "${@}" || exit 255
}

function print_info() {
  local BLUE="\033[0;34m"
  local NC="\033[0m"
  echo -e "${BLUE}${1}${NC}"
}

function print_warning() {
  local RED="\033[0;31m"
  local NC="\033[0m"
  echo -e "${RED}${1}${NC}"
}

function exit_with_error() {
  print_warning "error: ${1}"
  exit 255
}

function extract() {
  FILE="${1}"
  TYPE="${2}"
  if [ "$TYPE" = "zip" ]; then
    unzip -q "$FILE"
  elif [ "$TYPE" = "tar.gz" ]; then
    tar -xf "$FILE"
  else
    exit_with_error "Unsupported archive format"
  fi
}

function get_ifnexist() {
  LINK=$2
  FILE="${LINK##*/}"
  TYPE="$1"
  wget -nv -nc "$LINK"
  extract "$FILE" "$TYPE"
}

function require_sudo() {
  if [[ $EUID -ne 0 ]]; then
    print_info "Permission required, using root."
    sudo ${@}
  else
    ${@}
  fi
}

# function to cd ./install
#BASEDIR="$(pwd)" # basedir == folder ../install
function cd_to_installdir() {
  safe_cd "${INSTALL_DIR}"
}
# ---- end functions ----

# ---- start script ----

# Test ssh connection to gitlab
# if ssh -q git@gitlab.lrz.de; [ $? -eq 255 ]; then
#   exit_with_error "Could not ssh to/with gitlab.lrz.de. check your auth and ssh settings in ~/.ssh/";
# else
#   print_info "successfully authenticated ssh to/with gitlab.lrz.de"
# fi

print_info " *** Installation of commonocean-sim *** "
sleep 2

###### CommonOcean packages
print_info "Installing commonocean-io"
pip install commonocean-io==2025.1

cd_to_installdir
safe_cd commonocean-drivability-checker
print_info "Installing commonocean-dc"
pip install -e .
cd_to_installdir

cd_to_installdir
safe_cd commonocean_rules
print_info "Installing commonocean-rules"
pip install -e .
cd_to_installdir

print_info "Installing commonocean-sim"
cd ../src
pip install -e .

print_info "Installation script completed. Note that the conda environment needs to be activated in order to use the simulator."
sleep 5
exit 0
