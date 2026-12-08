.PHONY: build test test-race lint clean install

BINARY := promptevolve

build:
	go build -ldflags="-s -w" -o $(BINARY) ./cmd/promptevolve

test:
	go test -v ./...

test-race:
	go test -race ./...

vet:
	go vet ./...

install:
	go install ./cmd/promptevolve

clean:
	rm -f $(BINARY) $(BINARY).exe coverage.out
