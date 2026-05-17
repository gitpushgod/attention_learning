# 11.1 Networking Basics

## Purpose

AI services and distributed training depend on networks. You need the basic vocabulary to reason about latency and failure.

## Core Terms

- IP address: machine location on a network
- port: process endpoint
- DNS: name to address lookup
- TCP: reliable ordered byte stream
- UDP: datagram protocol
- TLS: encryption and identity
- HTTP: request-response protocol
- HTTP/2: multiplexed streams
- WebSocket: long-lived bidirectional connection
- gRPC: RPC framework often using HTTP/2 and protobuf

## Latency vs Bandwidth

Latency is delay.

Bandwidth is throughput.

Small requests can be latency-bound. Large transfers can be bandwidth-bound.

## Practice

Trace what happens when a client sends a request to `localhost:8000`.

## Project Checkpoint

Build a tiny `/health` HTTP service and measure request latency.
