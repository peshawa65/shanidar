"""Connections that only ever lead to the public internet, never into the network this computer is in. For links that somebody else chose: a model to
download (runner/sources.py), a page to read (web/fetch.py)."""
import ipaddress
import socket
import time

import httpcore

NAT64 = ipaddress.ip_network("64:ff9b::/96")
TRIED = 6                                 # addresses of one name. All are checked, but a name may have a hundred that never answer


class Refused(Exception):
    """It can't be reached, or may not be."""


class Private(Refused):
    """The address is inside a private network."""


def is_public(address: str) -> bool:
    """False for loopback, home and office networks, link-local, Tailscale/CGNAT (100.64.0.0/10), and for IPv6
    addresses that only wrap such an IPv4 one."""
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6:
        inside = [ip.ipv4_mapped, ip.sixtofour, *(ip.teredo or ())]
        if ip in NAT64:
            inside.append(ipaddress.ip_address(int(ip) & 0xFFFFFFFF))
        if (int(ip) >> 32) & 0xFDFFFFFF == 0x5EFE:         # ISATAP: the last four bytes are an IPv4 address
            inside.append(ipaddress.ip_address(int(ip) & 0xFFFFFFFF))
        if any(v4 is not None and not v4.is_global for v4 in inside):
            return False
        if ip.ipv4_mapped is not None or ip in NAT64:
            return True                       # its IPv4 address is public
        if ip.is_reserved or ip.is_site_local:             # ::127.0.0.1 and other old forms, and fec0::/10: Python calls them global
            return False
    return ip.is_global and not ip.is_multicast


class PublicOnly(httpcore.NetworkBackend):
    """Resolves a name once, checks every address, and connects to the very address it checked. So neither a redirect
    nor a name that changes its answer in between can lead into the private network."""
    refused, private = Refused, Private

    def __init__(self):
        self.real = httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            found = list(dict.fromkeys(i[4][0] for i in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)))
        except (OSError, UnicodeError):
            raise self.refused(f"{host} can't be found. Check the link and your internet connection") from None
        if not found or not all(is_public(a) for a in found):
            raise self.private(f"{host} is an address inside a private network, so the link isn't followed")
        found, end = found[:TRIED], None if timeout is None else time.monotonic() + timeout
        for i, address in enumerate(found):
            # the time is for all of them together, and one that doesn't answer leaves some of it for the others
            part = None if end is None else max(0.05, (end - time.monotonic()) / (len(found) - i))
            try:
                return self.real.connect_tcp(address, port, part, local_address, socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout):
                if i == len(found) - 1:
                    raise

    def connect_unix_socket(self, *a, **k):
        raise self.refused("that link is not valid")

    def sleep(self, seconds):
        self.real.sleep(seconds)
