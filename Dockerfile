FROM ghcr.io/nssac/mambascif

RUN mkdir -p /run/secrets

COPY config.json /
COPY scif /scif/
COPY sciduct.scif /
COPY VariantTrackingPublic.scif /

RUN --mount=type=secret,id=gh_token \
    scif install <(cat /*.scif) && rm -f /*.scif

RUN rm -rf /run/secrets || true

ENTRYPOINT ["scif"]

CMD ["shell"]