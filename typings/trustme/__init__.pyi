# SPDX-License-Identifier: MIT
# trustme's own annotations also accept pyOpenSSL's context, which is not
# installed, so the checker reads them as partly unknown. These cover the
# members the TLS tests call, with the standard library's context only.
import ssl
from datetime import datetime

class LeafCert:
    def configure_cert(self, ctx: ssl.SSLContext) -> None: ...

class CA:
    def __init__(self) -> None: ...
    def issue_cert(
        self,
        *identities: str,
        not_before: datetime | None = None,
        not_after: datetime | None = None,
    ) -> LeafCert: ...
    def configure_trust(self, ctx: ssl.SSLContext) -> None: ...
