.. _getting_started:

Getting started
===============

Open a database
---------------

From the SynRXN checkout, use Python 3.11 or newer to install the package and
its query dependencies.

.. code-block:: bash

   python -m venv .venv
   source .venv/bin/activate
   python -m pip install -e ".[query]"

Pass the path to your existing ``synrxn.duckdb`` file. This example lists the
tasks in the outcomes family.

.. code-block:: python

   from synrxn import open_database

   with open_database("synrxn.duckdb") as db:
       for task in db.tasks(family="outcomes"):
           print(task["task_id"], task["title"])

The 1.5.0 database has been built and verified locally. A public deposit is
pending. The :doc:`database guide <query_and_service>` lists the files and
shows how to read a source table, inspect its terms, and recover native assets.

Load a prepared file
--------------------

Use ``DataLoader`` to work with individual CSV and Parquet files. From a
checkout containing prepared data, load a sample by the dataset ID shown
in :doc:`data_records`.

.. code-block:: python

   from synrxn import DataLoader

   loader = DataLoader(task="aam", source="local", data_dir="Data")
   examples = loader.load("ecoli", nrows=5)

``DataLoader`` resolves this ID through ``Data/families/``. A code-only checkout
contains the package and catalogue metadata. To obtain a prepared table, use
its pinned source or follow the :doc:`reconstruction guide <data_concept>`.

Before evaluating a model
-------------------------

Use the :doc:`family browser <families>` to select a task and inspect the
table's observation unit, targets and eligibility. Follow the
:doc:`evaluation guide <task_evaluation>` for dependencies between rows and
split construction. Record the source revision, table identity, and split
membership with the results.
