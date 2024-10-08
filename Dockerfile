FROM ghcr.io/nssac/mambascif

ARG VERSION
ENV VERSION=${VERSION:-0.0.0}

RUN mkdir -p /run/secrets

COPY config.json /
COPY scif /scif/
COPY sciduct.scif /
COPY VariantTrackingPublic.scif /

RUN --mount=type=secret,id=gh_token \
    scif install /sciduct.scif && rm -f /sciduct.scif

RUN --mount=type=secret,id=gh_token \
    scif install /VariantTrackingPublic.scif && rm -f /VariantTrackingPublic.scif

RUN rm -rf /run/secrets || true

ENTRYPOINT ["scif"]

CMD ["shell"]