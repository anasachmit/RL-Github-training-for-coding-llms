import asyncio


async def fetch(url):
    """Fetch a URL."""
    await asyncio.sleep(0)
    return url.upper()


class Client:
    async def get(self, url):
        async with self.session() as s:
            return await s.get(url)

    async def stream(self):
        async for item in self.items():
            yield item
