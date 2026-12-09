import http from 'k6/http';
import { check } from 'k6';

const ids = JSON.parse(open('/work/ids.json'));

export const options = {
  scenarios: {
    load: {
      executor: 'constant-vus',
      vus: Number(__ENV.VUS || 16),
      duration: __ENV.DURATION || '20s',
    },
  },
  summaryTrendStats: ['avg', 'med', 'p(95)', 'p(99)'],
};

export default function () {
  const id = ids[Math.floor(Math.random() * ids.length)];
  const response = http.get(`${__ENV.TARGET}/find_similar_products?product_id=${id}&num_similar=10`);
  check(response, { 'status is 200': (r) => r.status === 200 });
}
