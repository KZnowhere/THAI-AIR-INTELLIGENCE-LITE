import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";

const root = process.cwd();
const baseline = JSON.parse(
  fs.readFileSync(
    path.join(root, "supabase/production-migration-baseline.json"),
    "utf8",
  ),
);

test("production migration inventory is ordered and reconciled", () => {
  assert.equal(baseline.migrations.length, baseline.remote_migration_count);
  const versions = baseline.migrations.map(([version]) => version);
  assert.deepEqual(versions, [...versions].sort());
  assert.equal(new Set(versions).size, versions.length);
  assert.deepEqual(
    baseline.migrations.at(-1),
    [baseline.remote_head.version, baseline.remote_head.name],
  );

  // Repository migration filenames are a checked-in projection of Production
  // history, not a timestamp mirror. Connector-applied migrations can have a
  // Production version that differs from the local reviewed filename, and
  // some connector-created setup migrations intentionally have no replayable
  // repository SQL file. The checksum inventory is therefore authoritative
  // for local files, while repository_migration_aliases maps any local version
  // to the exact remote migration it represents.
  const remoteNameByVersion = new Map(baseline.migrations);
  const aliases = baseline.repository_migration_aliases ?? {};
  const repositoryVersions = Object.keys(baseline.repository_statement_md5).sort();
  assert.ok(
    repositoryVersions.every(
      (version) => version >= baseline.repository_history_start,
    ),
    "repository checksum inventory contains a pre-history migration",
  );

  const expectedRepositoryFiles = repositoryVersions.map((localVersion) => {
    const alias = aliases[localVersion];
    const remoteVersion = alias?.remote_version ?? localVersion;
    const remoteName = remoteNameByVersion.get(remoteVersion);
    assert.ok(
      remoteName,
      `local migration ${localVersion} has no matching Production migration`,
    );
    if (alias?.remote_name) {
      assert.equal(
        alias.remote_name,
        remoteName,
        `migration alias name drifted for ${localVersion}`,
      );
    }
    return `${localVersion}_${remoteName}.sql`;
  });

  const actualRepositoryFiles = fs
    .readdirSync(path.join(root, "supabase/migrations"))
    .filter((file) => file.endsWith(".sql"))
    .sort();

  // Pending migrations are reviewed separately; never pretend they were applied
  // by changing the Production snapshot. Keep its checksums immutable.
  const pendingPath = path.join(root, 'supabase/pending-migrations.json');
  const pending = fs.existsSync(pendingPath)
    ? JSON.parse(fs.readFileSync(pendingPath, 'utf8')) : {};
  for (const [file, sha256] of Object.entries(pending)) {
    assert.match(file, /^\d{14}_.+\.sql$/);
    assert.ok(file.slice(0,14) > baseline.remote_head.version);
    assert.ok(!expectedRepositoryFiles.includes(file));
    const sql = fs.readFileSync(path.join(root, 'supabase/migrations', file), 'utf8').replace(/\r\n/g, '\n');
    assert.equal(crypto.createHash('sha256').update(sql).digest('hex'), sha256,
      `pending migration checksum changed: ${file}`);
  }

  assert.deepEqual(
    actualRepositoryFiles,
    [...expectedRepositoryFiles, ...Object.keys(pending)].sort(),
    "migrations must match Production history plus explicitly inventoried pending changes",
  );

  for (const file of expectedRepositoryFiles) {
    const version = file.split("_", 1)[0];
    const expectedMd5 = baseline.repository_statement_md5[version];
    assert.ok(expectedMd5, `missing Production/review checksum for ${file}`);

    const rawSql = fs
      .readFileSync(path.join(root, "supabase/migrations", file), "utf8")
      .replace(/\r\n/g, "\n");
    const sql = Buffer.from(rawSql);
    const hashes = [crypto.createHash("md5").update(sql).digest("hex")];
    if (sql.at(-1) === 10) {
      hashes.push(
        crypto
          .createHash("md5")
          .update(sql.subarray(0, -1))
          .digest("hex"),
      );
    }
    assert.ok(
      hashes.includes(expectedMd5),
      `${file} differs from the reviewed SQL statement checksum`,
    );
  }
});

test("bootstrap and superseded candidates cannot be replayed as migrations", () => {
  for (const directory of ["bootstrap", "archive"]) {
    assert.ok(fs.existsSync(path.join(root, "supabase", directory)));
  }

  const migrationFiles = fs.readdirSync(
    path.join(root, "supabase/migrations"),
  );
  assert.ok(migrationFiles.every((file) => /^\d{14}_.+\.sql$/.test(file)));
});

test("deferred forecast storage is outside the deployable history", () => {
  const folder = path.join(root, "supabase/proposals");
  const deferred = JSON.parse(fs.readFileSync(path.join(folder, "deferred.json"), "utf8"));
  const files = fs.readdirSync(folder).filter(file => file.endsWith(".sql")).sort();
  assert.deepEqual(files, Object.keys(deferred).sort());
  for (const file of files) {
    assert.match(file, /^\d{14}_\w+\.sql$/);
    const name = file.slice(15, -4);
    assert.ok(!baseline.migrations.some(([v, n]) => v === file.slice(0, 14) || n === name));
    assert.ok(!fs.existsSync(path.join(root, "supabase/migrations", file)));
    const sql = fs.readFileSync(path.join(folder, file), "utf8").replace(/\r\n/g, "\n");
    assert.equal(crypto.createHash("sha256").update(sql).digest("hex"), deferred[file]);
  }
});

test("remote statements cover the repository era, including remote-only maintenance", () => {
  const expected = baseline.migrations.map(([v]) => v).filter(v => v >= baseline.repository_history_start);
  assert.deepEqual(Object.keys(baseline.remote_statement_md5).sort(), expected);
  for (const v of expected) {
    assert.match(baseline.remote_statement_md5[v], /^[a-f0-9]{32}$/);
  }
  for (const [v, digest] of Object.entries(baseline.repository_statement_md5)) {
    if (!baseline.repository_migration_aliases[v]) {
      assert.equal(digest, baseline.remote_statement_md5[v]);
    }
  }
});
