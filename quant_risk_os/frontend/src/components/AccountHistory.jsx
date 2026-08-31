import React, { useEffect, useState } from "react";
import { fetchAccountDetail } from "../api";

export default function AccountHistory({ accountId }) {
  const [history, setHistory] = useState([]);

  useEffect(() => {
    async function load() {
      if (!accountId) {
        setHistory([]);
        return;
      }
      const detail = await fetchAccountDetail(accountId);
      setHistory(detail?.history || []);
    }
    load();
  }, [accountId]);

  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Account history</h2>
        <span>{accountId || "none"}</span>
      </div>
      {!history.length && <p className="panel-note">No posted transactions for this account.</p>}
      <div className="neighbor-list">
        {history.map((row) => (
          <div className="neighbor" key={row.transaction_id}>
            <span>
              {row.transaction_id}
              <small>
                {" "}
                {row.channel} · {row.location}
              </small>
            </span>
            <strong>${Number(row.amount).toFixed(0)}</strong>
            <em>{row.is_fraud ? "fraud label" : row.timestamp}</em>
          </div>
        ))}
      </div>
    </section>
  );
}
