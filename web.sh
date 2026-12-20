#!/bin/sh
# Apre la pagina web di inverenza-z (GgufWeb) su Linux e Mac: da qui si usano tutti i programmi. Prima serve sh build.sh.
exec sh "$(cd "$(dirname "$0")" && pwd)/inverenza-z.sh" web "$@"
