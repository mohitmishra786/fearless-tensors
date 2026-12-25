# Build and test the programs of the book. Everything goes through cargo.
#
#   make ch05                   build the programs of chapter 5
#   make test-ch05              run its tests
#   make exercise CH=05 N=2     test your attempt at exercise 2
#   make solution CH=05 N=2     run the same test on the solution
#   make outputs-ch05           write the output that the text shows
#   make bench-ch05             measure on this machine (minutes)
#   make test                   test the library and every chapter
#
# Chapters 16 and 17 write a story. They need a model of 61 MB, which is
# downloaded once into models/.

.PHONY: test ch16 ch17 chA exercise solution exercises-check clean
test: models/run.c
	cargo test --workspace
	cargo test --workspace --release

ch%:
	cargo build --release -p ch$*

ch16: models/run.c
	cargo build --release -p ch16
	target/release/write

ch17: models/run.c
	cargo build --release -p ch17
	python3 code/ch17/story.py

# Appendix A: build the page, and serve it until Ctrl-C
chA: models/run.c
	sh code/chA/build.sh
	@echo "open http://localhost:8000/"
	python3 -m http.server -d target/page 8000

test-ch16 outputs-ch16 bench-ch16: models/run.c

# The last file of the download. The script checks all of them.
models/run.c:
	sh tools/fetch-model.sh

test-ch%:
	cargo test -p tensor -p ch$*
	cargo test --release -p tensor -p ch$*

exercise:
	@test -n "$(CH)" && test -n "$(N)" || \
	  { echo "usage: make exercise CH=05 N=2"; exit 2; }
	cargo test -p ch$(CH) --features starter --test ex$(N)

solution:
	@test -n "$(CH)" && test -n "$(N)" || \
	  { echo "usage: make solution CH=05 N=2"; exit 2; }
	cargo test -p ch$(CH) --test ex$(N)

exercises-check:
	python3 tools/check_exercises.py $(CHAPTERS)

outputs-ch%:
	python3 tools/capture.py $*

bench-ch%:
	sh tools/measure.sh $*

clean:
	rm -rf target build
