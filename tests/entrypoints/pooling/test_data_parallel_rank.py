# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import AsyncMock, Mock

import pytest
import torch
from fastapi import Request

from vllm.entrypoints.pooling.embed.serving import ServingEmbedding
from vllm.entrypoints.pooling.types import PoolingEngineInput, PoolingServeContext
from vllm.inputs import tokens_input
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.pooling_params import PoolingParams
from vllm.v1.engine.async_llm import AsyncLLM


def _raw_request(header: str | None) -> Request:
    headers = [] if header is None else [(b"x-data-parallel-rank", header.encode())]
    return Request({"type": "http", "headers": headers})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header,rank", [(None, None), ("0", 0), ("1", 1), ("not-a-rank", None)]
)
async def test_pooling_requests_forward_data_parallel_rank(header, rank):
    """The X-data-parallel-rank header reaches every encode call of a request."""
    serving = object.__new__(ServingEmbedding)
    serving.request_logger = None
    serving.model_config = Mock()
    serving.engine_client = Mock()

    ctx = PoolingServeContext(
        request=Mock(),
        raw_request=_raw_request(header),
        model_name="model",
        request_id="embd-test",
        pooling_params=Mock(spec=PoolingParams),
        lora_request=None,
        priorities=None,
        prompt_extras=None,
        engine_inputs=[
            PoolingEngineInput(
                prompts=tokens_input(prompt_token_ids=[i]),
                params=PoolingParams(task="embed"),
                lora_requests=None,
                priorities=0,
            )
            for i in range(2)
        ],
    )

    generators = await serving._prepare_generators(ctx)

    assert len(generators) == 2
    calls = serving.engine_client.encode.call_args_list
    assert [call.kwargs["data_parallel_rank"] for call in calls] == [rank] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("rank", [None, 1])
async def test_async_llm_encode_forwards_data_parallel_rank(rank):
    llm = object.__new__(AsyncLLM)
    output = PoolingRequestOutput("req", PoolingOutput(torch.zeros(1)), [1], 0, True)
    queue = Mock(get_nowait=Mock(return_value=output), request_id="req")
    llm.add_request = AsyncMock(return_value=queue)

    outputs = [
        out
        async for out in llm.encode(
            tokens_input(prompt_token_ids=[1]),
            PoolingParams(task="embed"),
            "req",
            data_parallel_rank=rank,
        )
    ]

    assert outputs == [output]
    assert llm.add_request.call_args.kwargs["data_parallel_rank"] == rank
