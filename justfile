default:
    @just --list

build:
    cargo build

test:
    cargo test

fmt-check:
    cargo fmt --check

clippy:
    cargo clippy --all-targets -- -D warnings

[positional-arguments]
test-real home *options:
    SCULPTO_BODYSLIDE_HOME="{{home}}" cargo test -p sculpto-core --test real_data {{options}}

gate: fmt-check clippy test
