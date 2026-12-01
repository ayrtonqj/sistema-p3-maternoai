# ==============================================================================
# MaternoAI (INV-03) - Root Makefile
# ==============================================================================

PYTHON ?= python

.PHONY: help setup data train app test smoke lint

help:
	@cd maternoai && $(MAKE) help

setup:
	@cd maternoai && $(MAKE) setup

data:
	@cd maternoai && $(MAKE) data

train:
	@cd maternoai && $(MAKE) train

app:
	@cd maternoai && $(MAKE) app

test:
	@cd maternoai && $(MAKE) test

smoke:
	@cd maternoai && $(MAKE) smoke

lint:
	@cd maternoai && $(MAKE) lint
